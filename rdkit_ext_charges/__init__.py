"""Extended partial-charge models for RDKit molecules: ePEOP (graph) and eEEM (3D)."""

from rdkit_ext_charges.eeem import eeem_charges
from rdkit_ext_charges.epeop import peoe_charges


def epeop_charges(mol, n_iter=12):
    """ePEOP partial charges (Gasteiger-Marsili with the extended atom modes), one value per atom.

    Hydrogens should be explicit; charge held on implicit hydrogens is not returned.
    """
    return peoe_charges(mol, n_iter=n_iter, extend=True)[0]


__all__ = ["eeem_charges", "epeop_charges"]
