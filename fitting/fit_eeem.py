"""eEEM: EEM with bond-neighbour electronegativity/hardness corrections and
optional damped Coulomb. One linear solve per molecule, analytic Jacobian,
Levenberg-Marquardt with soft-L1 IRLS weights.

  (A_k(i) + sum_{j bonded i} c[k(i),k(j)])
    + (B_k(i) + sum_j d[k(i),k(j)]) q_i + sum_j kappa*f(r_ij) q_j = lambda
"""
import argparse, glob, hashlib, json, time
import numpy as np
from rdkit import Chem

R = "/path/to/9add_challenge/eem_oct2026/"
DATA = glob.glob(R + "outputs/eem_gxtb_prepared_*_all_topup_oct2026.jsonl")[0]
BASE = glob.glob(R + "outputs/eem_eem-gxtb-*-all-oct2026-seed1-s4-f100_trf_params.json")[0]
KAPPA = 0.5125
PT = Chem.GetPeriodicTable()


def inner_bucket(name):
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16) % 10


def load(limit=None):
    mols = []
    with open(DATA) as fh:
        for ln, line in enumerate(fh):
            if limit and ln >= limit:
                break
            r = json.loads(line)
            xyz = np.asarray(r["coords"], float)
            keys = [tuple(k) for k in r["keys"]]
            d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
            rc = np.array([PT.GetRcovalent(z) for z, _ in keys])
            bond = (d < 1.25 * (rc[:, None] + rc[None])) & (d > 0)
            mols.append(dict(name=r["name"], split=r["split"], fc=r["formal_charge"],
                             keys=keys, d=d, bond=bond,
                             y=np.asarray(r["target"], float),
                             inner=inner_bucket(r["source"] + r["name"])))
    return mols


def coulomb(d, gamma):
    n = len(d)
    with np.errstate(divide="ignore"):
        if gamma > 0:
            c = KAPPA / np.cbrt(d ** 3 + gamma ** 3)
        else:
            c = KAPPA / np.where(d > 0, d, 1.0)
    c[np.arange(n), np.arange(n)] = 0.0
    return c


class Model:
    def __init__(self, mols, fit_idx, pair_mode, min_count, gamma, hard_pairs, pair2='none'):
        self.gamma, self.hard_pairs = gamma, hard_pairs
        self.keys = sorted({k for m in mols for k in m["keys"]})
        kid = {k: i for i, k in enumerate(self.keys)}
        K = len(self.keys)

        def pair(ki, kj):
            if pair_mode == "key":
                return (ki, kj)
            if pair_mode == "elem":
                return (ki, kj[0])
            return None

        cnt = {}
        feats = []
        for m in mols:
            f = []
            if pair2 != "none" and "b2" not in m:
                b = m["bond"].astype(int)
                b2 = (b @ b > 0) & ~m["bond"]
                np.fill_diagonal(b2, False)
                m["b2"] = b2
            for i, ki in enumerate(m["keys"]):
                fi = []
                if pair_mode != "none":
                    for j in np.nonzero(m["bond"][i])[0]:
                        fi.append(pair(ki, m["keys"][j]))
                if pair2 != "none":
                    for j in np.nonzero(m["b2"][i])[0]:
                        kj = m["keys"][j]
                        fi.append(("2", ki, kj if pair2 == "key" else kj[0]))
                f.append(fi)
            feats.append(f)
        for idx in fit_idx:
            for fi in feats[idx]:
                for p in fi:
                    cnt[p] = cnt.get(p, 0) + 1
        self.pairs = sorted((p for p, c in cnt.items() if c >= min_count), key=repr)
        pid = {p: i for i, p in enumerate(self.pairs)}
        P = len(self.pairs)
        self.K, self.P = K, P
        self.nx = 2 * K + P * (2 if hard_pairs else 1)
        self.prep = []
        for m, f in zip(mols, feats):
            n = len(m["keys"])
            kk = np.array([kid[k] for k in m["keys"]])
            rows, cols = [], []
            for i, fi in enumerate(f):
                for p in fi:
                    if p in pid:
                        rows.append(i); cols.append(pid[p])
            rows, cols = np.array(rows, int), np.array(cols, int)
            # local column sets
            uk = np.unique(kk)
            up = np.unique(cols)
            Fk = np.zeros((n, len(uk))); Fk[np.arange(n), np.searchsorted(uk, kk)] = 1
            Fp = np.zeros((n, len(up)))
            if len(rows):
                np.add.at(Fp, (rows, np.searchsorted(up, cols)), 1)
            M0 = np.zeros((n + 1, n + 1))
            M0[:n, :n] = coulomb(m["d"], gamma)
            M0[:n, n] = -1; M0[n, :n] = 1
            gcols = [uk, K + uk, 2 * K + up]
            if hard_pairs:
                gcols.append(2 * K + P + up)
            self.prep.append(dict(n=n, kk=kk, uk=uk, up=up, Fk=Fk, Fp=Fp, M0=M0,
                                  y=m["y"], fc=m["fc"], gcols=np.concatenate(gcols)))

    def x0(self, base):
        x = np.zeros(self.nx)
        for i, k in enumerate(self.keys):
            a, b = base[k]
            x[i], x[self.K + i] = a, b
        return x

    def solve(self, p, x, jac=True):
        K, P, n = self.K, self.P, p["n"]
        A = x[p["uk"]] @ p["Fk"].T + p["Fp"] @ x[2 * K + p["up"]]
        B = x[K + p["uk"]] @ p["Fk"].T
        if self.hard_pairs:
            B = B + p["Fp"] @ x[2 * K + P + p["up"]]
        M = p["M0"].copy()
        M[np.arange(n), np.arange(n)] = B
        rhs = np.zeros(n + 1); rhs[:n] = -A; rhs[n] = p["fc"]
        if not jac:
            return np.linalg.solve(M, rhs)[:n], None
        Mi = np.linalg.inv(M)
        q = (Mi @ rhs)[:n]
        G = -Mi[:n, :n]
        Gq = G * q[None, :]
        blocks = [G @ p["Fk"], Gq @ p["Fk"], G @ p["Fp"]]
        if self.hard_pairs:
            blocks.append(Gq @ p["Fp"])
        return q, np.concatenate(blocks, axis=1)

    def predict(self, x, idx):
        return [self.solve(self.prep[i], x, jac=False)[0] for i in idx]

    def mae(self, x, idx):
        e = np.concatenate([np.abs(self.solve(self.prep[i], x, jac=False)[0] - self.prep[i]["y"])
                            for i in idx])
        return float(e.mean())

    def normal_eq(self, x, idx, fscale):
        JTJ = np.zeros((self.nx, self.nx)); JTr = np.zeros(self.nx); loss = 0.0
        for i in idx:
            p = self.prep[i]
            q, J = self.solve(p, x)
            r = q - p["y"]
            s = np.sqrt(1 + (r / fscale) ** 2)
            loss += float((2 * fscale ** 2 * (s - 1)).sum())
            w = 1 / s
            Jw = J * w[:, None]
            g = p["gcols"]
            JTJ[np.ix_(g, g)] += Jw.T @ J
            JTr[g] += Jw.T @ r
        return loss, JTJ, JTr

    def fit(self, x, idx, iters, fscale=0.08, ridge=1e-3, log=print):
        K = self.K
        reg = np.zeros(self.nx); reg[2 * K:] = ridge * len(idx)  # shrink pair terms to 0
        lam = 1e-2
        loss, JTJ, JTr = self.normal_eq(x, idx, fscale)
        loss += float(reg @ x ** 2)
        for it in range(iters):
            t = time.time()
            H = JTJ + np.diag(reg)
            g = JTr + reg * x
            while True:
                step = np.linalg.lstsq(H + lam * np.diag(np.diag(H) + 1e-9), -g, rcond=None)[0]
                xn = x + step
                if np.any(xn[K:2 * K] < 0.05):
                    lam *= 4; continue
                try:
                    ln, Jn, rn = self.normal_eq(xn, idx, fscale)
                    ln += float(reg @ xn ** 2)
                except np.linalg.LinAlgError:
                    ln = np.inf
                if ln < loss:
                    rel = (loss - ln) / loss
                    x, loss, JTJ, JTr = xn, ln, Jn, rn
                    lam = max(lam / 3, 1e-6)
                    break
                lam *= 4
                if lam > 1e6:
                    return x
            log(f"  it {it:3d} loss {loss:.4f} rel {rel:.2e} lam {lam:.1e} {time.time()-t:.1f}s")
            if rel < 1e-5:
                break
        return x


def load_base():
    d = json.load(open(BASE))
    return {(v["Z"], v["atom_type"]): (v["A"], v["B"]) for v in d.values()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair-mode", default="none", choices=["none", "elem", "key"])
    ap.add_argument("--min-count", type=int, default=50)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--hard-pairs", action="store_true")
    ap.add_argument("--pair2", default="none", choices=["none", "elem", "key"])
    ap.add_argument("--iters", type=int, default=0)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--final", action="store_true", help="fit on all train, score valid")
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    t = time.time()
    mols = load(a.limit)
    tr = [i for i, m in enumerate(mols) if m["split"] == "train"]
    va = [i for i, m in enumerate(mols) if m["split"] == "valid"]
    fit_idx = tr if a.final else [i for i in tr if mols[i]["inner"] != 0]
    dev_idx = va if a.final else [i for i in tr if mols[i]["inner"] == 0]
    model = Model(mols, fit_idx, a.pair_mode, a.min_count, a.gamma, a.hard_pairs, a.pair2)
    print(f"loaded {len(mols)} mols in {time.time()-t:.0f}s; K={model.K} P={model.P} nx={model.nx}", flush=True)
    x = model.x0(load_base())
    print(f"init  fit MAE {model.mae(x, fit_idx):.6f}  {'valid' if a.final else 'dev'} MAE {model.mae(x, dev_idx):.6f}", flush=True)
    if a.iters:
        x = model.fit(x, fit_idx, a.iters, ridge=a.ridge, log=lambda s: print(s, flush=True))
        print(f"final fit MAE {model.mae(x, fit_idx):.6f}  {'valid' if a.final else 'dev'} MAE {model.mae(x, dev_idx):.6f}", flush=True)
        out = dict(args=vars(a), keys=model.keys, pairs=model.pairs, x=x.tolist())
        json.dump(out, open(f"params_{a.tag}.json", "w"))
        rows = []
        for i in dev_idx:
            q = model.solve(model.prep[i], x, jac=False)[0]
            for k, qq, yy in zip(mols[i]["keys"], q, mols[i]["y"]):
                rows.append((f"{PT.GetElementSymbol(k[0])}:{k[1]}", qq, yy))
        import pandas as pd
        pd.DataFrame(rows, columns=["key", "pred", "target"]).to_parquet(f"pred_{a.tag}.parquet")
