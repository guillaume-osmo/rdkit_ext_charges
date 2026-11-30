"""Does the aromaticity convention used for atom typing matter? Retype, retrain, compare.

Conventions: rdkit (default aromaticity), mmff (MMFF94 aromaticity), kekule (no aromatic flags).
Same molecules, coordinates, targets and splits for the three; only the atom types change.
"""
import collections
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

W = "/path/to/work"
R = "/path/to/9add_challenge"
sys.path[:0] = [W, R, R + "/eem_oct2026", "/path/to/rdkit_ext_charges"]
import ccd_test
import fit_eeem as eeem
from rdkit_ext_charges import eeem as pkg

RDLogger.DisableLog("rdApp.*")
PT = Chem.GetPeriodicTable()
KW = dict(pair_mode="key", min_count=50, gamma=0.0, hard_pairs=True, pair2="key")


def typed(mol, conv):
    m = Chem.Mol(mol)
    if conv == "mmff":
        AllChem.MMFFGetMoleculeProperties(m)
    elif conv == "kekule":
        Chem.Kekulize(m, clearAromaticFlags=True)
    return pkg.atom_types(m), pkg.charged_sites(m)


def rec(name, split, fc, keys, xyz, y, site, cls="neutral"):
    xyz = np.asarray(xyz, float)
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    rc = np.array([PT.GetRcovalent(z) for z, _ in keys])
    bond = (d < 1.25 * (rc[:, None] + rc[None])) & (d > 0)
    return dict(name=name, split=split, fc=fc, keys=keys, d=d, bond=bond, y=np.asarray(y, float), inner=1,
                site=np.array(site), cls=cls)


def build(conv):
    smi = {}
    for f in glob.glob(R + "/eem_oct2026/outputs/rare_gxtb_batch_*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            if r.get("ok"):
                smi[r["name"]] = r["smiles"]
    mols = []
    for line in open(eeem.DATA):
        r = json.loads(line)
        if r["name"] not in smi:
            continue
        m = Chem.AddHs(Chem.MolFromSmiles(smi[r["name"]]))
        if [a.GetAtomicNum() for a in m.GetAtoms()] != [k[0] for k in r["keys"]]:
            continue
        keys, site = typed(m, conv)
        mols.append(rec(r["name"], r["split"], r["formal_charge"], keys, r["coords"], r["target"], site))
    parents = set()
    for line in open(f"{W}/ions_gxtb_all_rdkit2026092.jsonl"):
        r = json.loads(line)
        if not r.get("ok"):
            continue
        parents.add(r["parent"])
        keys, site = typed(Chem.AddHs(Chem.MolFromSmiles(r["smiles"])), conv)
        mols.append(rec(r["name"], "ion_" + r["split"], r["formal_charge"], keys, r["coords"], r["target"], site, r["cls"]))
    for line in open(ccd_test.CCD):
        r = json.loads(line)
        cid = r["name"][4:]
        if cid in parents:
            continue
        m = next(iter(Chem.SDMolSupplier(str(ccd_test.SDF / f"{cid}_ideal.sdf"), removeHs=False)))
        keys, site = typed(m, conv)
        mols.append(rec(r["name"], "ccd", r["formal_charge"], keys, r["coords"], r["target"], site))
    # population guard: a type with < 100 training atoms falls back to the charge-free type, then to the
    # most common type of that element
    train = [m for m in mols if m["split"] in ("train", "ion_train")]
    cnt = collections.Counter(k for m in train for k in m["keys"])
    common = {}
    for k, c in cnt.most_common():
        common.setdefault(k[0], k)

    def guard(k):
        if cnt[k] >= 100:
            return k
        b = (k[0], k[1] % 100) if k[1] >= 100 and k[1] not in (150, 250) else k
        return b if cnt[b] >= 100 else common.get(k[0], k)
    remapped = 0
    for m in mols:
        new = [guard(k) for k in m["keys"]]
        remapped += sum(a != b for a, b in zip(new, m["keys"]))
        m["keys"] = new
    return mols, remapped


def run(conv):
    mols, remapped = build(conv)
    S = lambda s: [i for i, m in enumerate(mols) if m["split"] == s]
    tr = S("train") + S("ion_train")
    model = eeem.Model(mols, tr, **KW)
    base = eeem.load_base()
    by_z = collections.defaultdict(list)
    for k, v in base.items():
        by_z[k[0]].append(v)
    x = np.zeros(model.nx)
    for i, k in enumerate(model.keys):
        a, b = base.get(k) or base.get((k[0], k[1] % 100)) or tuple(np.mean(by_z[k[0]], axis=0))
        x[i], x[model.K + i] = a, b
    x = model.fit(x, tr, 80, log=lambda s: None)
    out = dict(conv=conv, n_types=model.K, n_pairs=model.P, remapped_atoms=remapped,
               n_train=len(tr), fit=model.mae(x, tr))
    for s in ("valid", "ion_valid", "ccd"):
        idx = S(s)
        out[s] = model.mae(x, idx)
        out[s + "_n"] = len(idx)
    e = []
    for i in S("ion_valid"):
        q = model.solve(model.prep[i], x, jac=False)[0]
        e.extend(np.abs(q - mols[i]["y"])[mols[i]["site"]])
    out["ion_site"] = float(np.mean(e))
    arom_n = []
    for i in S("ccd"):
        q = model.solve(model.prep[i], x, jac=False)[0]
        arom_n.extend(np.abs(q - mols[i]["y"])[[k[0] == 7 for k in mols[i]["keys"]]])
    out["ccd_N"] = float(np.mean(arom_n))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(run, ["rdkit", "mmff", "kekule"]))
    json.dump(res, open(f"{W}/aromaticity_experiment.json", "w"), indent=1)
    for r in res:
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}))
