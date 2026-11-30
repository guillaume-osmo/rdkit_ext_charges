"""Build a pool of charged molecules from CCD parents and compute g-xTB charges.

  build : ionise CCD SMILES by class  -> ion_pool.csv
  run   : ETKDG+MMFF (as the October pipeline) + local g-xTB -> ions_gxtb.jsonl
"""
import argparse
import collections
import hashlib
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

W = "/path/to/work"
R = "/path/to/9add_challenge"
sys.path[:0] = [W, R, R + "/eem_oct2026"]
import gx
import rare_extension_pipeline as rep

RDLogger.DisableLog("rdApp.*")
SDF = Path(R) / "eem_oct2026/external/eemv1_ccd_ideal_sdf"
POOL = Path(W) / "ion_pool.csv"
import rdkit

assert rdkit.__version__ == "2026.09.2", rdkit.__version__
OUT = Path(W) / "ions_gxtb_rdkit2026092.jsonl"

# class -> (SMARTS whose first atom is the site, charge change)
SITES = {
    "carboxylate": ("[OX2H1;$(O-[CX3]=O)]", -1),
    "phenolate": ("[OX2H1;$(O-c)]", -1),
    "sulfonate": ("[OX2H1;$(O-[SX4](=O)=O)]", -1),
    "phosphate": ("[OX2H1;$(O-[PX4]=O)]", -1),
    "thiolate": ("[SX2H1;$(S-[#6])]", -1),
    "azolide": ("[nX3H1;r5;$(n:n),$(n:c:n)]", -1),
    "sulfonamide_N": ("[NX3H1;$(N-S(=O)=O)]", -1),
    "ammonium": ("[NX3;!$(N-[C,S,P]=[O,S,N]);!$(N-a);!$(N-[O,N]);!$(N-[SX4]);!$(N-C#N)]", +1),
    "anilinium": ("[NX3;$(N-c);!$(N-[C,S,P]=[O,S,N]);!$(N-[O,N]);!$(N-[SX4])]", +1),
    "pyridinium": ("[nX2;r6]", +1),
    "azolium": ("[nX2;r5]", +1),
    "amidinium": ("[NX2;$(N=[CX3]-[NX3]);!$(N-[O,N])]", +1),
}
MULTI = {  # class -> list of site classes applied together
    "zwitterion": ["carboxylate", "ammonium"],
    "dicarboxylate": ["carboxylate", "carboxylate"],
    "diammonium": ["ammonium", "ammonium"],
}
PATT = {k: Chem.MolFromSmarts(v[0]) for k, v in SITES.items()}


def ionise(smiles, classes, rng):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) != 0 or any(a.GetFormalCharge() for a in mol.GetAtoms()):
        return None
    rw = Chem.RWMol(mol)
    used = set()
    for c in classes:
        sites = [m[0] for m in mol.GetSubstructMatches(PATT[c]) if m[0] not in used]
        if not sites:
            return None
        i = rng.choice(sites)
        used.add(i)
        a = rw.GetAtomWithIdx(i)
        dq = SITES[c][1]
        h = a.GetTotalNumHs() + dq
        if h < 0:
            return None
        a.SetFormalCharge(dq)
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(h)
    try:
        Chem.SanitizeMol(rw)
    except Exception:
        return None
    return Chem.MolToSmiles(rw)


def build(args):
    rng = random.Random(20261130)
    parents = []
    for line in open(Path(R) / "eem_oct2026/outputs/eemv1_gxtb_prepared_17769.jsonl"):
        cid = json.loads(line)["name"][4:]
        for m in Chem.SDMolSupplier(str(SDF / f"{cid}_ideal.sdf"), removeHs=True, sanitize=True):
            if m is not None and m.GetNumHeavyAtoms() <= args.max_heavy:
                parents.append((cid, Chem.MolToSmiles(m)))
            break
    rng.shuffle(parents)
    rows, seen, n = [], set(), collections.Counter()
    todo = {**{k: [k] for k in SITES}, **MULTI}
    for cid, smi in parents:
        for cls, sites in todo.items():
            if n[cls] >= args.per_class:
                continue
            ion = ionise(smi, sites, rng)
            if ion is None or ion in seen:
                continue
            seen.add(ion)
            n[cls] += 1
            rows.append(dict(name=f"ion_{cls}_{n[cls]:04d}", cls=cls, parent=cid, smiles=ion,
                             charge=Chem.GetFormalCharge(Chem.MolFromSmiles(ion))))
    pd.DataFrame(rows).to_csv(POOL, index=False)
    print(len(rows), dict(n))


def one(row):
    name, cls, parent, smiles = row
    try:
        prep = rep.mol_with_coords(smiles)
    except Exception:
        prep = None
    if prep is None:
        return dict(name=name, ok=False, error="embed_failed")
    mol, xyz = prep
    zs = [a.GetAtomicNum() for a in mol.GetAtoms()]
    fc = Chem.GetFormalCharge(mol)
    q = gx.run(zs, xyz, fc)
    if q is None:
        return dict(name=name, ok=False, error="gxtb_failed")
    split = "valid" if int(hashlib.md5(parent.encode()).hexdigest()[:8], 16) % 5 == 0 else "train"
    return dict(source="ion_gxtb_batch", name=name, cls=cls, parent=parent, smiles=smiles, ok=True,
                split=split, formal_charge=fc, keys=rep.atom_keys(mol), rdkit_version=rdkit.__version__,
                atom_fc=[a.GetFormalCharge() for a in mol.GetAtoms()],
                bonds=[[b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble()] for b in mol.GetBonds()],
                coords=xyz.tolist(), target=q.tolist())


def run(args):
    pool = pd.read_csv(POOL)
    done = set()
    if OUT.exists():
        done = {json.loads(l)["name"] for l in open(OUT)}
    rows = [(r.name_, r.cls, r.parent, r.smiles) for r in pool.rename(columns={"name": "name_"}).itertuples()
            if r.name_ not in done]
    if args.limit:
        rows = rows[: args.limit]
    print("to run", len(rows), flush=True)
    ok = 0
    with ProcessPoolExecutor(args.workers) as ex, open(OUT, "a") as fh:
        for i, rec in enumerate(ex.map(one, rows, chunksize=4)):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            ok += bool(rec.get("ok"))
            if (i + 1) % 100 == 0:
                print(f"{i+1}/{len(rows)} ok {ok}", flush=True)
    print(f"done {ok}/{len(rows)} ok", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--per-class", type=int, default=300)
    b.add_argument("--max-heavy", type=int, default=30)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--limit", type=int)
    a = ap.parse_args()
    {"build": build, "run": run}[a.cmd](a)
