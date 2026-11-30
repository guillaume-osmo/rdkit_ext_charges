"""Extended partial-charge models for RDKit molecules: ePEOP, ePEOP-BCC (graph) and eEEM (3D)."""

import json
from pathlib import Path

from rdkit_ext_charges.eeem import eeem_charges
from rdkit_ext_charges.epeop import peoe_charges
from rdkit_ext_charges.epeop_bcc import peoe_charges_bcc

_BCC_PARAMS = None


def epeop_charges(mol, n_iter=12):
    """ePEOP partial charges (Gasteiger-Marsili with the extended atom modes), one value per atom.

    Hydrogens should be explicit; charge held on implicit hydrogens is not returned.
    """
    return peoe_charges(mol, n_iter=n_iter, extend=True)[0]


def epeop_bcc_charges(mol, n_iter=12):
    """ePEOP-BCC partial charges: the PEOE algorithm with one (a, b, c) per AM1-BCC-like atom
    type, fitted to AM1-BCC charges. Hydrogens should be explicit."""
    global _BCC_PARAMS
    if _BCC_PARAMS is None:
        raw = json.loads((Path(__file__).parent / "data" / "epeop_bcc_params.json").read_text())
        _BCC_PARAMS = {t: tuple(p) for t, p in raw["params"].items()}
    return peoe_charges_bcc(mol, n_iter=n_iter, params=_BCC_PARAMS)[0]


__all__ = ["eeem_charges", "epeop_charges", "epeop_bcc_charges"]
