import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from rdkit_ext_charges import eeem_charges, epeop_charges
from rdkit_ext_charges import eeem

REF = json.loads((Path(__file__).parent / "data" / "reference.json").read_text())


def _mol(rec):
    mol = Chem.AddHs(Chem.MolFromSmiles(rec["smiles"]))
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, p in enumerate(rec["coords"]):
        conf.SetAtomPosition(i, p)
    mol.AddConformer(conf)
    return mol


@pytest.mark.parametrize("rec", REF, ids=[r["name"] for r in REF])
def test_eeem_reference(rec):
    mol = _mol(rec)
    q = eeem_charges(mol)
    assert np.abs(q - np.array(rec["eeem"])).max() < 1e-5
    assert abs(q.sum() - Chem.GetFormalCharge(mol)) < 1e-9
    assert np.abs(q - np.array(rec["gxtb"])).mean() < 0.03


def test_eeem_types_before_mmff():
    """MMFF switches the molecule to MMFF aromaticity in place; typing must not depend on that."""
    mol = _mol(next(r for r in REF if "pyridinium" in r["name"]))
    before = eeem.atom_types(mol)
    AllChem.MMFFGetMoleculeProperties(mol)
    Chem.SanitizeMol(mol)
    assert eeem.atom_types(mol) == before


def test_eeem_unknown_element_raises():
    mol = Chem.AddHs(Chem.MolFromSmiles("C[Hg]C"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    with pytest.raises(KeyError):
        eeem_charges(mol)


@pytest.mark.parametrize("smiles", ["CCO", "c1ccccc1C(=O)N", "CS(=O)(=O)Nc1ccccc1", "ClCCBr"])
def test_epeop_matches_gasteiger_on_covered_atoms(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.ComputeGasteigerCharges(mol)
    ref = np.array([a.GetDoubleProp("_GasteigerCharge") for a in mol.GetAtoms()])
    assert np.abs(epeop_charges(mol) - ref).max() < 1e-6


@pytest.mark.parametrize("smiles", ["C[Se]C", "C[As](C)C", "OP(=O)(O)OC", "OB(O)c1ccccc1"])
def test_epeop_covers_new_atoms(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    q = epeop_charges(mol)
    assert np.isfinite(q).all()
    assert abs(q.sum()) < 1e-6


@pytest.mark.parametrize("smiles", ["CCO", "OP(=O)(O)OC", "C[Si](C)(C)O", "CC(=O)Nc1ccccc1"])
def test_epeop_bcc_runs(smiles):
    from rdkit_ext_charges import epeop_bcc_charges
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    q = epeop_bcc_charges(mol)
    assert np.isfinite(q).all()
    assert abs(q.sum()) < 1e-6
