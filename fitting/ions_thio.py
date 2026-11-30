"""Add-on ion classes: dithiocarboxylate (S-C=S) and thiocarboxylate (S-C=O) anions from CCD acids."""
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

W = "/path/to/work"
sys.path.insert(0, W)
import ions

RDLogger.DisableLog("rdApp.*")
RXN = {
    "dithiocarboxylate": AllChem.ReactionFromSmarts("[CX3:1](=[OX1:2])[OX2H1:3]>>[C:1](=[S:2])[S-:3]"),
    "thiocarboxylate": AllChem.ReactionFromSmarts("[CX3:1](=[OX1:2])[OX2H1:3]>>[C:1](=[O:2])[S-:3]"),
}
POOL = Path(W) / "ion_pool_thio.csv"
OUT = Path(W) / "ions_gxtb_thio_rdkit2026092.jsonl"
PER_CLASS = 125

if __name__ == "__main__":
    rng = random.Random(20261130)
    base = pd.read_csv(ions.POOL)
    parents = base[base.cls == "carboxylate"][["parent"]].drop_duplicates()
    # carboxylic-acid parents: recover the neutral SMILES from the CCD SDF
    rows, seen, n = [], set(), {k: 0 for k in RXN}
    cands = []
    for line in open(Path(ions.R) / "eem_oct2026/outputs/eemv1_gxtb_prepared_17769.jsonl"):
        cid = json.loads(line)["name"][4:]
        for m in Chem.SDMolSupplier(str(ions.SDF / f"{cid}_ideal.sdf"), removeHs=True, sanitize=True):
            if m is not None and m.GetNumHeavyAtoms() <= 30 and not any(a.GetFormalCharge() for a in m.GetAtoms()):
                cands.append((cid, m))
            break
    rng.shuffle(cands)
    for cid, m in cands:
        for cls, rxn in RXN.items():
            if n[cls] >= PER_CLASS:
                continue
            prods = rxn.RunReactants((m,))
            if not prods:
                continue
            p = prods[0][0]
            try:
                Chem.SanitizeMol(p)
            except Exception:
                continue
            smi = Chem.MolToSmiles(p)
            if smi in seen:
                continue
            seen.add(smi)
            n[cls] += 1
            rows.append((f"ion_{cls}_{n[cls]:04d}", cls, cid, smi))
    pd.DataFrame(rows, columns=["name", "cls", "parent", "smiles"]).to_csv(POOL, index=False)
    print(n, flush=True)
    ok = 0
    with ProcessPoolExecutor(6) as ex, open(OUT, "w") as fh:
        for rec in ex.map(ions.one, rows, chunksize=4):
            fh.write(json.dumps(rec) + "\n")
            ok += bool(rec.get("ok"))
    print(f"done {ok}/{len(rows)} ok", flush=True)
    split = pd.Series([json.loads(l).get("split") for l in open(OUT)]).value_counts().to_dict()
    print(split)
