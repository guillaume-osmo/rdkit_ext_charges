"""Gasteiger vs ePEOP vs EEM vs eEEM against g-xTB, on independent CCD neutrals and held-out ions."""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

W = "/path/to/work"
R = "/path/to/9add_challenge"
sys.path[:0] = [W, R, R + "/eem_oct2026"]
import ccd_test
import fit_eeem as eeem
import eeem2
import peoe_extended as pe
import rare_extension_pipeline as rep

RDLogger.DisableLog("rdApp.*")
PT = Chem.GetPeriodicTable()


def topo(mol):
    """(RDKit Gasteiger, ePEOP) per atom; NaN where the method has no value."""
    m = Chem.Mol(mol)
    AllChem.ComputeGasteigerCharges(m)
    g = np.array([a.GetDoubleProp("_GasteigerCharge") for a in m.GetAtoms()])
    try:
        e = pe.peoe_charges(mol, extend=True)[0]
    except Exception:
        e = np.full(mol.GetNumAtoms(), np.nan)
    return g, e


if __name__ == "__main__":
    P = json.load(open(f"{W}/params_i_eeem_ion.json"))
    neutral = eeem.load()
    ions = eeem2.load_ions("ion")
    ion_parents = {m["parent"] for m in ions}
    ccd, _ = ccd_test.load_ccd({k for m in neutral + ions for k in m["keys"]})
    ccd = [m for m in ccd if m["name"][4:] not in ion_parents]
    mols = neutral + ions + ccd
    S = lambda s: [i for i, m in enumerate(mols) if m["split"] == s]
    model = eeem.Model(mols, S("train") + S("ion_train"), **P["kw"])
    x = np.array(P["x"])
    assert len(x) == model.nx and [repr(p) for p in model.pairs] == [repr(eval(repr(p))) for p in model.pairs]
    base = eeem.load_base()
    full = dict(base)
    for k in set(model.keys) - set(base):
        t = {7: 16, 8: 22, 16: 33}[k[0]] if k[1] in (150, 151, 250) else ({7: 11, 8: 21, 16: 31}.get(k[0], 1) if k[1] in (100, 200) else k[1] % 100)
        full[k] = base[(k[0], t)]
    x_eem = np.zeros(model.nx)
    x_eem[: 2 * model.K] = model.x0(full)[: 2 * model.K]

    ion_smiles = {}
    for line in open(f"{W}/ions_gxtb_all_rdkit2026092.jsonl"):
        r = json.loads(line)
        if r.get("ok"):
            ion_smiles[r["name"]] = (r["smiles"], r["coords"])
    rows, bad = [], collections.Counter()
    for setname, idx in (("ccd_indep", S("ccd")), ("ion_valid", S("ion_valid"))):
        for n, i in enumerate(idx):
            m = mols[i]
            if setname == "ccd_indep":
                rd = next(iter(Chem.SDMolSupplier(str(ccd_test.SDF / f"{m['name'][4:]}_ideal.sdf"), removeHs=False)))
            else:
                smi, xyz = ion_smiles[m["name"]]
                rd = Chem.AddHs(Chem.MolFromSmiles(smi))  # topology only; coordinates come from the record
            if [a.GetAtomicNum() for a in rd.GetAtoms()] != [k[0] for k in m["keys"]]:
                bad["order"] += 1
                continue
            g, e = topo(rd)
            q0 = model.solve(model.prep[i], x_eem, jac=False)[0]
            q1 = model.solve(model.prep[i], x, jac=False)[0]
            site = m.get("site", np.zeros(len(g), bool))
            for j, k in enumerate(m["keys"]):
                rows.append((setname, m["name"], m.get("cls", "neutral"), PT.GetElementSymbol(k[0]),
                             m["y"][j], g[j], e[j], q0[j], q1[j], bool(site[j])))
            if n % 3000 == 0:
                print(setname, n, len(idx), flush=True)
    print("skipped", dict(bad))
    df = pd.DataFrame(rows, columns=["set", "name", "cls", "el", "target", "gasteiger", "epeop", "eem", "eeem", "site"])
    df.to_parquet(f"{W}/compare_atoms.parquet")
