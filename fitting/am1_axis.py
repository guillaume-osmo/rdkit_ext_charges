"""Two reference axes on the same molecules: AM1-BCC (cached, July) and g-xTB (computed here).

  build : conformers (RDKit 2026.09.2, ETKDG seed 42 + MMFF, the July protocol) + g-xTB -> am1_axis.jsonl
  eval  : Gasteiger, ePEOP, ePEOP-BCC, EEM, eEEM against both references, and the references against each other
"""
import collections
import glob
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

W = "/path/to/work"
R = "/path/to/9add_challenge"
sys.path[:0] = [W, R, "/path/to/rdkit_ext_charges"]
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from rdkit_ext_charges import eeem as pkg

RDLogger.DisableLog("rdApp.*")
OUT = f"{W}/am1_axis.jsonl"


def one(job):
    import gx
    smi, q = job
    m = Chem.AddHs(Chem.MolFromSmiles(smi))
    types = pkg.atom_types(m)  # typed before MMFF
    if AllChem.EmbedMolecule(m, randomSeed=42) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(m)
    except Exception:
        pass
    xyz = m.GetConformer().GetPositions()
    zs = [a.GetAtomicNum() for a in m.GetAtoms()]
    g = gx.run(zs, xyz, Chem.GetFormalCharge(m))
    if g is None or len(g) != len(q):
        return None
    return dict(smi=smi, types=types, coords=xyz.tolist(), gxtb=g.tolist(), am1bcc=list(map(float, q)),
                charge=Chem.GetFormalCharge(m))


def build():
    import rdkit
    assert rdkit.__version__ == "2026.09.2", rdkit.__version__
    D = pickle.load(open(f"{R}/outputs/epeop_bcc_refs.pkl", "rb"))
    jobs = [(r["smi"], r["q"]) for r in D]
    n = 0
    with ProcessPoolExecutor(6) as ex, open(OUT, "w") as fh:
        for rec in ex.map(one, jobs, chunksize=4):
            if rec:
                fh.write(json.dumps(rec) + "\n")
                n += 1
    print(f"{n}/{len(jobs)} molecules with both references")


def evaluate():
    import pandas as pd
    import epeop_bcc as EB
    import peoe_extended as pe
    J = json.load(open(f"{W}/epeop_bcc_refit.json"))
    PB = {t: tuple(p) for t, p in zip(J["types"], J["params"])}
    PB["Si.oxy"] = PB["Si.sp3"]  # Si.oxy was added to the typing after the references were typed; never fitted
    base = json.load(open(glob.glob(R + "/eem_oct2026/outputs/eem_eem-gxtb-*-all-oct2026-seed1-s4-f100_trf_params.json")[0]))
    eem_p = dict(A={(v["Z"], v["atom_type"]): v["A"] for v in base.values()},
                 B={(v["Z"], v["atom_type"]): v["B"] for v in base.values()}, a1={}, b1={}, a2={}, b2={}, kappa=0.5125)
    full = pkg._params()
    rows, skipped = [], collections.Counter()
    for line in open(OUT):
        r = json.loads(line)
        m = Chem.AddHs(Chem.MolFromSmiles(r["smi"]))
        g = Chem.Mol(m)
        AllChem.ComputeGasteigerCharges(g)
        q_g = [a.GetDoubleProp("_GasteigerCharge") for a in g.GetAtoms()]
        q_e = pe.peoe_charges(m, extend=True)[0]
        q_b = EB.peoe_charges_bcc(m, params=PB)[0]
        t_full = pkg.atom_types(m, known=set(full["A"]))
        t_neutral = [(a.GetAtomicNum(), pkg.neutral_type(a)) for a in m.GetAtoms()]
        try:
            q_eem = pkg.eeem_charges_from_types(t_neutral, r["coords"], r["charge"], eem_p)
            q_eeem = pkg.eeem_charges_from_types(t_full, r["coords"], r["charge"], full)
        except KeyError:
            skipped["no_eem_type"] += 1
            q_eem = q_eeem = np.full(len(q_g), np.nan)
        for i, a in enumerate(m.GetAtoms()):
            rows.append((r["smi"], a.GetSymbol(), r["am1bcc"][i], r["gxtb"][i], q_g[i], q_e[i], q_b[i], q_eem[i], q_eeem[i]))
    df = pd.DataFrame(rows, columns=["smi", "el", "am1bcc", "gxtb", "gasteiger", "epeop", "epeop_bcc", "eem", "eeem"])
    df.to_parquet(f"{W}/am1_axis_atoms.parquet")
    print("molecules", df.smi.nunique(), "atoms", len(df), "skipped", dict(skipped))
    pd.set_option("display.width", 200)
    M = ["gasteiger", "epeop", "epeop_bcc", "eem", "eeem"]
    out = {}
    for ref in ("am1bcc", "gxtb"):
        out[ref] = {}
        for m_ in M + [x for x in ("am1bcc", "gxtb") if x != ref]:
            ok = np.isfinite(df[m_]) & (df[m_].abs() < 5)
            out[ref][m_] = dict(mae=float((df[m_][ok] - df[ref][ok]).abs().mean()),
                                r=float(np.corrcoef(df[m_][ok], df[ref][ok])[0, 1]), coverage=float(ok.mean()))
        print(f"\nagainst {ref}:")
        print(pd.DataFrame(out[ref]).T.round(4).to_string())
    json.dump(out, open(f"{W}/am1_axis_summary.json", "w"), indent=1)
    # the two references against each other, per element
    t = {}
    for el, d in df.groupby("el"):
        if len(d) < 100:
            continue
        s, c = np.polyfit(d.gxtb, d.am1bcc, 1)
        t[el] = dict(n=len(d), mean_am1bcc=d.am1bcc.mean(), mean_gxtb=d.gxtb.mean(),
                     mae=(d.am1bcc - d.gxtb).abs().mean(), r=np.corrcoef(d.am1bcc, d.gxtb)[0, 1], slope=s,
                     mae_epeop_bcc_vs_am1=(d.epeop_bcc - d.am1bcc).abs().mean(), mae_eeem_vs_gxtb=(d.eeem - d.gxtb).abs().mean())
    t = pd.DataFrame(t).T
    t.to_csv(f"{W}/am1_vs_gxtb_by_element.csv")
    print("\nAM1-BCC vs g-xTB per element:")
    print(t.round(3).to_string())


if __name__ == "__main__":
    {"build": build, "eval": evaluate}[sys.argv[1]]()
