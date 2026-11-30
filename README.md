# rdkit_ext_charges

Two extensions of the fast partial-charge models that ship with RDKit.

| Model | Input | What it extends | Reference charges |
|---|---|---|---|
| **ePEOP** | molecular graph | Gasteiger-Marsili (PEOE): adds P(V), Se, As, B | Espaloma (AM1-BCC-like), PM6 |
| **eEEM** | one 3D conformer | EEM: adds I, Si, B, Se, As, ions, and neighbour-dependent terms | g-xTB |

```python
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit_ext_charges import eeem_charges, epeop_charges

mol = Chem.AddHs(Chem.MolFromSmiles("C[Se]c1cccc(C(=O)[O-])c1"))
q_graph = epeop_charges(mol)          # no conformer needed

AllChem.EmbedMolecule(mol, randomSeed=42)
q_3d = eeem_charges(mol)              # sums to the formal charge (-1)
```

Install with `pip install -e .` and run the tests with `pytest`.

## What changed

**ePEOP** is a Python reimplementation of RDKit's Gasteiger code that reproduces RDKit on
the atoms RDKit covers. It adds oxidation-state-aware atom modes (`po`...`po4`, `aso`...,
`seo`...) and fitted `(a, b, c)` parameters for P(V), Se, As and B.

**eEEM** keeps the single linear solve of EEM and changes the two per-atom terms: the
electronegativity and the hardness of an atom get a correction for each bonded neighbour
and each second neighbour, by atom type. It adds atom types for charged sites and uses
the corrected total-charge constraint, so the charges of an ion sum to its formal charge.

## Accuracy

Mean absolute error against g-xTB atomic charges, in electrons (lower is better).

| Set | Gasteiger | ePEOP | EEM (refit to g-xTB) | eEEM |
|---|---:|---:|---:|---:|
| CCD neutrals, independent (14,873 molecules) | 0.091 | 0.092 | 0.027 | **0.011** |
| Rare-atom neutrals, held out (5,507) | 0.104 | 0.103 | 0.023 | **0.009** |
| Ions, held out (837) | 0.100 | 0.101 | 0.040 | **0.017** |

ePEOP has the same absolute error as Gasteiger against g-xTB because it was fitted to a
different charge scale. What it adds is coverage: Gasteiger returns a value for 76% of the
atoms in the rare-atom set, ePEOP for all of them.

Details, per-element results and limits are in [paper/eeem_epeop.pdf](paper/eeem_epeop.pdf).

## Things to know

- **eEEM is tied to g-xTB charges.** It is not a drop-in replacement for the NPA-based
  parameters behind `rdMolDescriptors.CalcEEMcharges`.
- **Type before MMFF.** Atom types use RDKit's default aromaticity. RDKit's MMFF setup
  switches a molecule to MMFF aromaticity in place; re-sanitize the molecule (or compute
  the charges first) if you optimise it with MMFF.
- **Elements covered by eEEM:** H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I. Any other
  element raises `KeyError`.
- **Known weak spots:** dithioacid anions (too few training examples) and imine nitrogen.

## Layout

- `rdkit_ext_charges/` - the package: `epeop.py`, `eeem.py`, `data/eeem_params.json`.
- `fitting/` - the scripts that produced the eEEM parameters and the comparison. They are
  kept for provenance; their data paths are placeholders.
- `results/` - the summary tables behind the paper.
- `data/ion_pool.csv` - the 4,293 ions used for fitting and testing (SMILES, class, parent).
- `paper/` - the note describing both models.

## References

- J. Gasteiger and M. Marsili, *Tetrahedron* **36**, 3219 (1980).
- W. J. Mortier, S. K. Ghosh and S. Shankar, *J. Am. Chem. Soc.* **108**, 4315 (1986).
- T. Raček et al., *J. Cheminform.* **8**, 57 (2016).
- RDKit: Open-source cheminformatics, https://www.rdkit.org.
- G. Godin, EEM atomic partial charges in the RDKit (`rdMolDescriptors.CalcEEMcharges`).
