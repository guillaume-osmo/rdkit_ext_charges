"""Same four methods on the held-out rare-atom neutrals (B, Si, P, S, Se, As, I ...)."""
import glob
import json
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

W = "/path/to/work"
R = "/path/to/9add_challenge"
sys.path[:0] = [W, R, R + "/eem_oct2026"]
import compare
import fit_eeem as eeem
import eeem2

RDLogger.DisableLog("rdApp.*")
PT = Chem.GetPeriodicTable()

if __name__ == "__main__":
    P = json.load(open(f"{W}/params_i_eeem_ion.json"))
    neutral = eeem.load()
    ions = eeem2.load_ions("ion")
    mols = neutral + ions
    S = lambda s: [i for i, m in enumerate(mols) if m["split"] == s]
    model = eeem.Model(mols, S("train") + S("ion_train"), **P["kw"])
    x = np.array(P["x"])
    assert len(x) == model.nx
    base = eeem.load_base()
    full = dict(base)
    for k in set(model.keys) - set(base):
        t = {7: 16, 8: 22, 16: 33}[k[0]] if k[1] in (150, 151, 250) else ({7: 11, 8: 21, 16: 31}.get(k[0], 1) if k[1] in (100, 200) else k[1] % 100)
        full[k] = base[(k[0], t)]
    x_eem = np.zeros(model.nx)
    x_eem[: 2 * model.K] = model.x0(full)[: 2 * model.K]

    smiles = {}
    for f in glob.glob(R + "/eem_oct2026/outputs/rare_gxtb_batch_*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            if r.get("ok"):
                smiles[r["name"]] = r["smiles"]
    rows, skipped = [], 0
    for i in S("valid"):
        m = mols[i]
        if m["name"] not in smiles:
            continue
        rd = Chem.AddHs(Chem.MolFromSmiles(smiles[m["name"]]))
        if [a.GetAtomicNum() for a in rd.GetAtoms()] != [k[0] for k in m["keys"]]:
            skipped += 1
            continue
        g, e = compare.topo(rd)
        q0 = model.solve(model.prep[i], x_eem, jac=False)[0]
        q1 = model.solve(model.prep[i], x, jac=False)[0]
        for j, k in enumerate(m["keys"]):
            rows.append(("rare_valid", m["name"], "neutral", PT.GetElementSymbol(k[0]), m["y"][j], g[j], e[j],
                         q0[j], q1[j], False))
    print("molecules", len({r[1] for r in rows}), "skipped", skipped)
    df = pd.DataFrame(rows, columns=["set", "name", "cls", "el", "target", "gasteiger", "epeop", "eem", "eeem", "site"])
    old = pd.read_parquet(f"{W}/compare_atoms.parquet")
    pd.concat([old[old.set != "rare_valid"], df]).to_parquet(f"{W}/compare_atoms.parquet")
