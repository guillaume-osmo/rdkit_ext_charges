"""Score EEM (October best) and eEEM on the original EEMv1 CCD set, re-keyed."""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

W = "/path/to/work"
R = "/path/to/9add_challenge"
sys.path[:0] = [W, R, R + "/eem_oct2026"]
import fit_eeem as eeem
import rare_extension_pipeline as rep

sys.path.insert(0, "/path/to/rdkit_ext_charges")
from rdkit_ext_charges import eeem as pkg

RDLogger.DisableLog("rdApp.*")
PT = Chem.GetPeriodicTable()
SDF = Path(R) / "eem_oct2026/external/eemv1_ccd_ideal_sdf"
CCD = Path(R) / "eem_oct2026/outputs/eemv1_gxtb_prepared_17769.jsonl"


def load_ccd(train_keys):
    out, why = [], collections.Counter()
    for line in open(CCD):
        r = json.loads(line)
        cid = r["name"][4:]
        mol = None
        for m in Chem.SDMolSupplier(str(SDF / f"{cid}_ideal.sdf"), removeHs=False, sanitize=True):
            mol = m
            break
        if mol is None:
            why["sdf_unreadable"] += 1
            continue
        zs = [a.GetAtomicNum() for a in mol.GetAtoms()]
        xyz = np.asarray(r["coords"], float)
        if zs != [k[0] for k in r["keys"]] or np.abs(mol.GetConformer().GetPositions() - xyz).max() > 1e-3:
            why["order_mismatch"] += 1
            continue
        keys = pkg.atom_types(mol, known=train_keys)
        if not set(keys) <= train_keys:
            why["unseen_key"] += 1
            continue
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
        rc = np.array([PT.GetRcovalent(z) for z in zs])
        bond = (d < 1.25 * (rc[:, None] + rc[None])) & (d > 0)
        out.append(dict(name=r["name"], split="ccd", fc=r["formal_charge"], keys=keys, d=d, bond=bond,
                        y=np.asarray(r["target"], float), inner=1,
                        smiles=Chem.MolToSmiles(Chem.RemoveHs(mol))))
    return out, why


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "f_kh_p2k"
    P = json.load(open(f"{W}/params_{tag}.json"))
    a = P["args"]
    mols = eeem.load()
    tr = [i for i, m in enumerate(mols) if m["split"] == "train"]
    train_keys = {k for m in mols for k in m["keys"]}
    ccd, why = load_ccd(train_keys)
    print("CCD usable", len(ccd), "dropped", dict(why), flush=True)
    allm = mols + ccd
    model = eeem.Model(allm, tr, a["pair_mode"], a["min_count"], a["gamma"], a["hard_pairs"], a.get("pair2", "none"))
    x = np.array(P["x"])
    assert len(x) == model.nx
    x0 = model.x0(eeem.load_base())
    idx = list(range(len(mols), len(allm)))
    rows = []
    for i in idx:
        p = model.prep[i]
        q0 = model.solve(p, x0, jac=False)[0]
        q1 = model.solve(p, x, jac=False)[0]
        miss = (p["Fp"].sum(1) < allm[i]["bond"].sum(1))  # atom has a neighbour pair with no fitted term
        for k, a0, a1, y, ms in zip(allm[i]["keys"], q0, q1, p["y"], miss):
            rows.append((allm[i]["name"], f"{PT.GetElementSymbol(k[0])}:{k[1]}", a0, a1, y, bool(ms)))
    df = pd.DataFrame(rows, columns=["name", "key", "eem", "eeem", "target", "missing_pair"])
    df.to_parquet(f"{W}/ccd_pred_{tag}.parquet")
    df["e0"] = (df.eem - df.target).abs()
    df["e1"] = (df.eeem - df.target).abs()
    print(f"atoms {len(df)}  EEM MAE {df.e0.mean():.5f}  eEEM MAE {df.e1.mean():.5f}  "
          f">0.04: {(df.e0 > .04).mean():.4f} -> {(df.e1 > .04).mean():.4f}")
    print(f"atoms with an unfitted neighbour pair: {df.missing_pair.mean():.4f}; "
          f"eEEM MAE there {df[df.missing_pair].e1.mean():.5f} vs elsewhere {df[~df.missing_pair].e1.mean():.5f}")
    g = df.groupby("key").agg(n=("e0", "size"), eem=("e0", "mean"), eeem=("e1", "mean"))
    pd.set_option("display.width", 200)
    print(g.sort_values("eeem", ascending=False).round(4).to_string())
    pm = df.groupby("name").agg(e0=("e0", "mean"), e1=("e1", "mean"))
    print(f"molecules where eEEM is worse than EEM: {(pm.e1 > pm.e0).mean():.3f}")
