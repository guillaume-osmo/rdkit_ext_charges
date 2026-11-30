"""eEEM with charged molecules: zero-shot score, then refit with ions.

Sets: neutral train/valid (October data), ion train/valid (split by CCD parent),
CCD neutrals whose id is not an ion parent (independent).
"""
import argparse
import collections
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem

W = "/path/to/work"
sys.path.insert(0, W)
import fit_eeem as eeem

sys.path.insert(0, "/path/to/rdkit_ext_charges")
from rdkit_ext_charges import eeem as pkg

PT = Chem.GetPeriodicTable()


def ion_keys(r, mode):
    """Types from the packaged typing (RDKit aromaticity), on the molecule rebuilt from SMILES."""
    mol = Chem.AddHs(Chem.MolFromSmiles(r["smiles"]))
    assert [a.GetAtomicNum() for a in mol.GetAtoms()] == [k[0] for k in r["keys"]]
    base = [(a.GetAtomicNum(), pkg.neutral_type(a)) for a in mol.GetAtoms()]
    site = pkg.charged_sites(mol)
    return (base if mode == "base" else pkg.atom_types(mol)), base, site


def load_ions(mode):
    mols = []
    for line in open(f"{W}/ions_gxtb_all_rdkit2026092.jsonl"):
        r = json.loads(line)
        if not r.get("ok"):
            continue
        xyz = np.asarray(r["coords"], float)
        keys, base_keys, site = ion_keys(r, mode)
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
        rc = np.array([PT.GetRcovalent(z) for z, _ in keys])
        bond = (d < 1.25 * (rc[:, None] + rc[None])) & (d > 0)
        mols.append(dict(name=r["name"], split="ion_" + r["split"], fc=r["formal_charge"], keys=keys, d=d,
                         base_keys=base_keys,
                         bond=bond, y=np.asarray(r["target"], float), inner=1, cls=r["cls"],
                         parent=r["parent"], site=np.array(site), atom_fc=r["atom_fc"]))
    # population guard: an ion key with < 100 training atoms falls back to its base key
    cnt = collections.Counter(k for m in mols if m["split"] == "ion_train" for k in m["keys"])
    for m in mols:
        m["keys"] = [k if (k == b or cnt[k] >= 100) else b for k, b in zip(m["keys"], m["base_keys"])]
    return mols


def report(model, x, mols, sets, label):
    out = {}
    for name, idx in sets.items():
        out[name] = model.mae(x, idx) if idx else float("nan")
    print(label + " | " + "  ".join(f"{k} {v:.5f}" for k, v in out.items()), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="base", choices=["base", "ion"])
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--plain", action="store_true", help="plain EEM (no neighbour terms)")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    neutral = eeem.load()
    ions = load_ions(a.keys)
    sys.path[:0] = ["/path/to/9add_challenge",
                    "/path/to/9add_challenge/eem_oct2026"]
    import ccd_test
    ion_parents = {m["parent"] for m in ions}
    ccd, _ = ccd_test.load_ccd({k for m in neutral + ions for k in m["keys"]})
    ccd = [m for m in ccd if m["name"][4:] not in ion_parents]
    mols = neutral + ions + ccd
    S = lambda s: [i for i, m in enumerate(mols) if m["split"] == s]
    sets = {"neutral_valid": S("valid"), "ion_valid": S("ion_valid"), "ccd_indep": S("ccd")}
    tr_n, tr_i = S("train"), S("ion_train")
    print(f"neutral train {len(tr_n)} ion train {len(tr_i)} ion valid {len(sets['ion_valid'])} ccd indep {len(sets['ccd_indep'])}")

    kw = dict(pair_mode="none" if a.plain else "key", min_count=50, gamma=0.0,
              hard_pairs=not a.plain, pair2="none" if a.plain else "key")

    # 1) neutral-only fit, zero-shot on ions (only meaningful with base keys)
    base = eeem.load_base()
    full = dict(base)
    key_counts = collections.Counter(k for i in tr_i for k in mols[i]["keys"])
    for k in {k for m in ions for k in m["keys"]} - set(base):
        # initialise a new ion key from its parent type
        t = {7: 16, 8: 22, 16: 33}[k[0]] if k[1] in (150, 151, 250) else ({7: 11, 8: 21, 16: 31}.get(k[0], 1) if k[1] in (100, 200) else k[1] % 100)
        full[k] = base[(k[0], t)]
        print("new key", k, "train atoms", key_counts[k])
    if a.keys == "base":
        m0 = eeem.Model(mols, tr_n, **kw)
        x = m0.x0(full)
        report(m0, x, mols, sets, "October EEM params          ")
        if not a.plain:
            P = json.load(open(f"{W}/params_f_kh_p2k.json"))
            assert len(P["x"]) == m0.nx
            report(m0, np.array(P["x"]), mols, sets, "eEEM neutral-only (zero-shot)")

    # 2) refit with ions
    m1 = eeem.Model(mols, tr_n + tr_i, **kw)
    x = m1.x0(full)
    x = m1.fit(x, tr_n + tr_i, a.iters, log=lambda s: None)
    res = report(m1, x, mols, sets, f"refit with ions [{a.keys}{' plain' if a.plain else ''}] P={m1.P}")
    json.dump(dict(args=vars(a), kw=kw, keys=m1.keys, pairs=m1.pairs, x=x.tolist(), res=res),
              open(f"{W}/params_{a.tag}.json", "w"))
    rows = []
    for i in sets["ion_valid"]:
        q = m1.solve(m1.prep[i], x, jac=False)[0]
        for k, qq, yy, st in zip(mols[i]["keys"], q, mols[i]["y"], mols[i]["site"]):
            rows.append((mols[i]["name"], mols[i]["cls"], f"{PT.GetElementSymbol(k[0])}:{k[1]}", qq, yy, bool(st)))
    pd.DataFrame(rows, columns=["name", "cls", "key", "pred", "target", "site"]).to_parquet(f"{W}/ionpred_{a.tag}.parquet")
