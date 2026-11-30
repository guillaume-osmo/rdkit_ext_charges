# rdkit_ext_charges

Extensions of the two fast partial-charge models that ship with RDKit.

| Model | Input | What it extends | Fitted to |
|---|---|---|---|
| **eEEM** | one 3D conformer | EEM: neighbour-dependent terms, ions, and I, Si, B, Se, As | g-xTB |
| **ePEOP** | molecular graph | Gasteiger-Marsili (PEOE): adds P(V), Se, As, B | Espaloma, PM6 |
| **ePEOP-BCC** | molecular graph | PEOE with one parameter set per AM1-BCC-like atom type | AM1-BCC |

```python
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit_ext_charges import eeem_charges, epeop_charges, epeop_bcc_charges

mol = Chem.AddHs(Chem.MolFromSmiles("C[Se]c1cccc(C(=O)[O-])c1"))
q_graph = epeop_charges(mol)          # no conformer needed
q_bcc = epeop_bcc_charges(mol)        # AM1-BCC-like scale (no Se, As or B reference)

AllChem.EmbedMolecule(mol, randomSeed=42)
q_3d = eeem_charges(mol)              # sums to the formal charge (-1)
```

Install with `pip install -e .` and run the tests with `pytest`.

## What is new in eEEM

1. **Neighbour effect.** The electronegativity and the hardness of an atom get a
   correction for each bonded neighbour and each second neighbour, by atom type. It is
   still one linear solve per molecule.
2. **Gradient-based fit.** The 1,602 parameters are fitted with the analytic Jacobian of
   the charge solve (Levenberg-Marquardt). The original EEM parameterisation software
   used derivative-free search.
3. **Little data per new atom type.** A new class of charged atom reaches its error
   plateau with 25 to 90 training ions.

It also adds atom types for charged sites and uses the corrected total-charge
constraint, so the charges of an ion sum to its formal charge.

## Accuracy

Mean absolute error against g-xTB atomic charges, in electrons (lower is better).

| Set | Gasteiger | ePEOP | EEM (refit to g-xTB) | eEEM |
|---|---:|---:|---:|---:|
| CCD neutrals, independent (14,783 molecules) | 0.091 | 0.092 | 0.027 | **0.011** |
| Rare-atom neutrals, held out (5,507) | 0.104 | 0.103 | 0.023 | **0.009** |
| Ions, held out (887) | 0.100 | 0.101 | 0.040 | **0.016** |

### Judge each model against its own reference

AM1-BCC and g-xTB charges are different quantities. On the same 950 molecules they
differ from each other by 0.119 e on average.

| Model | Error against AM1-BCC | Error against g-xTB |
|---|---:|---:|
| Gasteiger | 0.149 | 0.093 |
| ePEOP | 0.132 | 0.097 |
| ePEOP-BCC | **0.043** (0.045 held out) | 0.113 |
| EEM (refit to g-xTB) | 0.126 | 0.027 |
| eEEM | 0.119 | **0.012** |

Details, per-element results and limits are in [paper/eeem_epeop.pdf](paper/eeem_epeop.pdf).

## Things to know

- **eEEM is tied to g-xTB charges.** It is not a drop-in replacement for the NPA-based
  parameters behind `rdMolDescriptors.CalcEEMcharges`.
- **Type before MMFF.** Atom types use RDKit's default aromaticity. RDKit's MMFF setup
  switches a molecule to MMFF aromaticity in place; re-sanitize the molecule (or compute
  the charges first) if you optimise it with MMFF.
- **Elements covered by eEEM:** H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I. Any other
  element raises `KeyError`.
- **Known weak spots of eEEM:** imine nitrogen and phosphorus in drug-like phosphates.
- **ePEOP phosphorus** follows the larger Espaloma scale, so it is further from g-xTB
  than plain Gasteiger and closer to AM1-BCC.

## Layout

- `rdkit_ext_charges/` - the package: `eeem.py`, `epeop.py`, `epeop_bcc.py` and the
  parameter files in `data/`.
- `fitting/` - the scripts that produced the parameters and the comparisons. They are
  kept for provenance; their data paths are placeholders.
- `results/` - the summary tables behind the paper.
- `data/` - the ion lists used for fitting and testing (SMILES, class, parent).
- `paper/` - the note describing the models.

## References

- J. Gasteiger and M. Marsili, *Tetrahedron* **36**, 3219 (1980).
- W. J. Mortier, S. K. Ghosh and S. Shankar, *J. Am. Chem. Soc.* **108**, 4315 (1986).
- T. Raček et al., *J. Cheminform.* **8**, 57 (2016).
- RDKit: Open-source cheminformatics, https://www.rdkit.org.
- G. Godin, EEM atomic partial charges in the RDKit (`rdMolDescriptors.CalcEEMcharges`).
- A. Jakalian, D. B. Jack and C. I. Bayly, *J. Comput. Chem.* **23**, 1623 (2002).
- G. Godin, mlxmolkit: molecular modelling on Apple silicon with MLX, https://github.com/guillaume-osmo/mlxmolkit
  (source of the AM1-BCC and PM6 reference charges).
