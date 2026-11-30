"""Packaged eEEM inference must equal the fitting code, on CCD neutrals and held-out ions."""
import json, sys
import numpy as np
from rdkit import Chem, RDLogger
W = "/path/to/work"
R = "/path/to/9add_challenge"
sys.path[:0] = [W, R, R + "/eem_oct2026", "/path/to/rdkit_ext_charges"]
import ccd_test, eeem, eeem2
from rdkit_ext_charges import eeem as pkg
RDLogger.DisableLog("rdApp.*")
P = json.load(open(f"{W}/params_i_eeem_ion.json"))
neutral = eeem.load(); ions = eeem2.load_ions("ion")
ccd, _ = ccd_test.load_ccd({k for m in neutral + ions for k in m["keys"]}); ccd = ccd[::20]
mols = neutral + ions + ccd
S = lambda s: [i for i, m in enumerate(mols) if m["split"] == s]
model = eeem.Model(mols, S("train") + S("ion_train"), **P["kw"]); x = np.array(P["x"])
rec = {}
for l in open(f"{W}/ions_gxtb_all_rdkit2026092.jsonl"):
    r = json.loads(l); rec[r["name"]] = r
import collections
diff = collections.Counter()
worst = {"ccd": 0.0, "ion": 0.0}; nkey = 0; n = {"ccd": 0, "ion": 0}
for i in S("ccd") + S("ion_valid"):
    m = mols[i]
    if m["split"] == "ccd":
        rd = next(iter(Chem.SDMolSupplier(str(ccd_test.SDF / f"{m['name'][4:]}_ideal.sdf"), removeHs=False))); kind = "ccd"
    else:
        r = rec[m["name"]]; rd = Chem.AddHs(Chem.MolFromSmiles(r["smiles"]))
        conf = Chem.Conformer(rd.GetNumAtoms())
        for a, c in enumerate(r["coords"]): conf.SetAtomPosition(a, c)
        rd.AddConformer(conf); kind = "ion"
    q_fit = model.solve(model.prep[i], x, jac=False)[0]
    q_pkg = pkg.eeem_charges(rd)
    tp = pkg.atom_types(rd, known=set(pkg._params()["A"]))
    if tp != list(m["keys"]):
        nkey += 1
        for u, v in zip(tp, m["keys"]):
            if u != v: diff[(kind, u, v)] += 1
    worst[kind] = max(worst[kind], float(np.abs(q_fit - q_pkg).max())); n[kind] += 1
print("molecules", n, "type mismatches", nkey, "max |dq| package vs fit", worst)

print(diff.most_common(20))
