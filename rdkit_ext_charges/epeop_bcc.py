"""ePEOP-BCC: the Gasteiger PEOE engine RETYPED onto the AM1-BCC atom-type vocabulary instead of the coarse
element+hybridisation modes. Goal (per the granularity analysis): the O 8-vs-2, C 8-vs-3, N 9-vs-3 finer
typing that fixes the ePEOP paper's oxygen/carbon limit, and one atom-type scheme shared with PM6/AM1-BCC so
the BCC charge data trains ePEOP directly. Same PEOE math as peoe_extended (imported), only the per-atom
(a,b,c) key changes. Atom types:
  * H,C,N,O,S,B,As,Se  -> the exact BCC atom-SMARTS fragments (ordered specific->general, first-match-wins)
  * P                  -> KEEP ePEOP's finer oxo modes (po/po2/po3/po4/sp2/sp3) — BCC is coarser (only PX4)
  * Si                 -> KEEP ePEOP's hybridisation modes
  * F/Cl/Br/I          -> aryl vs alkyl split (the paper's halogen fix; BCC has one type each)
Params are fitted per type to AM1-BCC over drug-space non-metals (fit_epeop_bcc.py).
"""
import numpy as np
from rdkit import Chem
from rdkit_ext_charges.epeop import (IONXH, DAMP, DAMP_SCALE, EPS, split_charge_conjugated,
                           base_mode, oxo_mode, PEOE_PARAMS, EXTENDED_PARAMS)

# ---- BCC atom-type SMARTS, ordered specific->general per element (first match wins) ----
# names carry a human tag; the SMARTS are the exact fragments extracted from the AM1-BCC SMIRKS table.
BCC_SMARTS = [
    ("H",        "[#1]"),
    # --- Carbon (8) ---
    ("C.carbonyl","[#6X3$(*=[#8,#16])]"),      # C=O / C=S  (carbonyl, carboxyl, amide, thio)
    ("C.sp2=NP",  "[#6X3$(*=[#7,#15])]"),       # C=N / C=P  (imine, amidine)
    ("C.sp2=C",   "[#6X3$(*=[#6])]"),           # C=C  (alkene)
    ("C.aro_het", "[#6a$(*~[#7aX2,#8aX2])]"),   # aromatic C adjacent to aromatic N/O
    ("C.aro",     "[#6a]"),                      # aromatic C
    ("C.sp2",     "[#6X3]"),                     # other trigonal C
    ("C.sp",      "[#6X1,#6X2]"),                # sp / allene C
    ("C.sp3",     "[#6X4]"),                     # sp3 C
    # --- Nitrogen (9) ---
    ("N.nitro",   "[$([#7X3](-[#8X1])=[#8X1]),$([#7X3](=[#8X1])=[#8X1])]"),
    ("N.quat",    "[#7X4+1]"),                   # quaternary ammonium
    ("N.plus",    "[#7X3+1]"),                   # protonated / cationic
    ("N.aro",     "[#7a]"),                      # aromatic N
    ("N.nitrile", "[#7X1,#7X2+1]"),              # nitrile / diazo
    ("N.imine",   "[#7X2+0,#7X2-1]"),            # imine / pyridine-like divalent
    ("N.amine",   "[#7X4,#7X3,#7X2-1]"),         # amine / amide (broad X3/X4)
    ("N.other",   "[#7X3]"),                     # generic trivalent N fallback
    # --- Oxygen (8) ---
    ("O.oxplus",  "[#8X3+1]"),
    ("O.plus",    "[#8X2+1]"),
    ("O.anion",   "[#8X1-1]"),                   # carboxylate / oxo-anion
    ("O.amideO",  "[#8X1$(*=[#6r]@[#7r,#8r])]"), # ring-carbonyl O (lactam/lactone)
    ("O.esterO",  "[#8X1$(*=[#6X3]-[#8X2])]"),   # ester carbonyl O
    ("O.carbonyl","[#8X1]"),                     # generic =O (ketone/aldehyde/sulfonyl/phosphoryl)
    ("O.ether",   "[#8X2]"),                     # ether / hydroxyl (divalent)
    # --- Sulfur (6) ---
    ("S.anion",   "[#16X1-1]"),
    ("S.sulfone", "[#16X4]"),                    # SO2
    ("S.sulfoxide","[#16X3]"),                   # S=O
    ("S.thione",  "[#16X1]"),                    # =S
    ("S.thioeth", "[#16X2]"),                    # thioether / thiol
    # --- Boron (finer: O-ligand boronic/borate vs borane; PEOE charge is very ligand-dependent) ---
    ("B.tetra.oxy", "[#5X4$(*~[#8])]"), ("B.tetra", "[#5X4]"),
    ("B.tri.oxy",   "[#5X3$(*~[#8])]"), ("B.tri", "[#5X3]"),
    # --- Arsenic (finer: arsonate As(V) with >=3 O vs the rest) ---
    ("As.penta.o3", "[#33X4$(*(~[#8])(~[#8])~[#8])]"), ("As.penta", "[#33X4]"),
    ("As.tri", "[#33X3]"), ("As.di", "[#33X2]"),
    # --- Selenium (4) ---
    ("Se.high",   "[#34X4]"), ("Se.mid", "[#34X3]"), ("Se.aro", "[#34a]"), ("Se.low", "[#34X1,#34X2]"),
    # --- Silicon (finer: silanol/siloxane Si-O vs silane; non-oxy Si falls to Si.sp*/base_mode) ---
    ("Si.oxy",    "[#14X4$(*~[#8])]"),
]
_COMPILED = [(nm, Chem.MolFromSmarts(sm)) for nm, sm in BCC_SMARTS]
_HALO = {9: "F", 17: "Cl", 35: "Br", 53: "I"}

def bcc_type_mol(mol):
    """Per-atom AM1-BCC-style type string. SMARTS first-match-wins for H/C/N/O/S/B/As/Se; P via oxo modes,
    Si via hybridisation, halogens split aryl/alkyl; element+X fallback for anything uncovered."""
    n = mol.GetNumAtoms(); types = [None] * n
    for nm, patt in _COMPILED:
        if patt is None: continue
        for m in mol.GetSubstructMatches(patt):
            i = m[0]
            if types[i] is None: types[i] = nm
    for i, a in enumerate(mol.GetAtoms()):
        if types[i] is not None: continue
        z = a.GetAtomicNum()
        if z == 15:   types[i] = "P." + oxo_mode(a, base_mode(a) or "sp3")     # po/po2/po3/po4/sp2/sp3
        elif z == 14: types[i] = "Si." + (base_mode(a) or "sp3")
        elif z in _HALO:
            aryl = any(nb.GetIsAromatic() for nb in a.GetNeighbors())
            types[i] = f"{_HALO[z]}.{'ar' if aryl else 'al'}"
        else:         types[i] = f"{a.GetSymbol()}.X{a.GetTotalDegree()}"       # rare-element fallback
    return types

# ---- warm-start (a,b,c): map each BCC type to the nearest current-ePEOP mode ----
def _seed():
    P = EXTENDED_PARAMS
    seed = {"X": (0.0, 0.0, 0.0)}
    m = {  # BCC type -> ePEOP (elem,mode) to copy as starting point
      "H":("H","*"),
      "C.carbonyl":("C","sp2"),"C.sp2=NP":("C","sp2"),"C.sp2=C":("C","sp2"),"C.aro_het":("C","sp2"),
      "C.aro":("C","sp2"),"C.sp2":("C","sp2"),"C.sp":("C","sp"),"C.sp3":("C","sp3"),
      "N.nitro":("N","sp2"),"N.quat":("N","sp3"),"N.plus":("N","sp3"),"N.aro":("N","sp2"),
      "N.nitrile":("N","sp"),"N.imine":("N","sp2"),"N.amine":("N","sp3"),"N.other":("N","sp3"),
      "O.oxplus":("O","sp3"),"O.plus":("O","sp3"),"O.anion":("O","sp2"),"O.amideO":("O","sp2"),
      "O.esterO":("O","sp2"),"O.carbonyl":("O","sp2"),"O.ether":("O","sp3"),
      "S.anion":("S","sp3"),"S.sulfone":("S","so2"),"S.sulfoxide":("S","so"),"S.thione":("S","sp2"),"S.thioeth":("S","sp3"),
      "B.tetra.oxy":("B","sp3"),"B.tetra":("B","sp3"),"B.tri.oxy":("B","sp2"),"B.tri":("B","sp2"),
      "As.penta.o3":("As","aso3"),"As.penta":("As","aso3"),"As.tri":("As","sp3"),"As.di":("As","sp3"),
      "Se.high":("Se","seo2"),"Se.mid":("Se","seo"),"Se.aro":("Se","sp3"),"Se.low":("Se","sp3"),
      "Si.oxy":("Si","sp3"),"Si.sp3":("Si","sp3"),"Si.sp2":("Si","sp2"),"Si.sp":("Si","sp"),
      "F.ar":("F","sp3"),"F.al":("F","sp3"),"Cl.ar":("Cl","sp3"),"Cl.al":("Cl","sp3"),
      "Br.ar":("Br","sp3"),"Br.al":("Br","sp3"),"I.ar":("I","sp3"),"I.al":("I","sp3"),
      "P.sp3":("P","sp3"),"P.sp2":("P","sp2"),"P.po":("P","po"),"P.po2":("P","po2"),"P.po3":("P","po3"),"P.po4":("P","po4"),
    }
    for t,(e,md) in m.items():
        seed[t] = P.get((e,md), P.get((e,"sp3"), (8.0,9.0,1.5)))
    return seed
INIT_PARAMS = _seed()

def _abc_array(mol, params):
    types = bcc_type_mol(mol); n = len(types)
    abc = np.zeros((n, 3))
    for i, t in enumerate(types): abc[i] = params.get(t, params["X"])
    return abc, types

def peoe_charges_bcc(mol, n_iter=12, params=None, return_types=False):
    """Faithful Gasteiger PEOE with per-BCC-atom-type (a,b,c). Same math as peoe_extended.peoe_charges."""
    if params is None: params = INIT_PARAMS
    atoms = list(mol.GetAtoms()); n = len(atoms)
    abc, types = _abc_array(mol, params)
    ionX = abc.sum(1).copy()
    for i, at in enumerate(atoms):
        if at.GetAtomicNum() == 1: ionX[i] = IONXH
    hpar = np.array(params["H"]); charges = np.zeros(n); hChrg = np.zeros(n)
    split_charge_conjugated(mol, charges)
    nbrs = [[nb.GetIdx() for nb in at.GetNeighbors()] for at in atoms]; nHs = [at.GetTotalNumHs() for at in atoms]
    damp = DAMP
    for _ in range(n_iter):
        energ = abc[:,0] + charges*(abc[:,1] + abc[:,2]*charges); newq = charges.copy()
        for i in range(n):
            dq = 0.0
            for j in nbrs[i]:
                dx = energ[j]-energ[i]; sgn = 1 if dx>=0 else 0
                dq += dx/(sgn*(ionX[i]-ionX[j])+ionX[j])
            if nHs[i] > 0:
                qH = hChrg[i]/nHs[i]; enrH = hpar[0]+qH*(hpar[1]+hpar[2]*qH)
                dx = enrH-energ[i]; sgn = 1 if dx>=0 else 0; dqH = dx/(sgn*(ionX[i]-IONXH)+IONXH)
                dq += nHs[i]*dqH; hChrg[i] -= nHs[i]*dqH*damp
            newq[i] = charges[i] + damp*dq
        charges = newq; damp *= DAMP_SCALE
    return (charges, hChrg, types) if return_types else (charges, hChrg)

def peoe_batch_bcc(mols, n_iter=12, params=None):
    """Vectorized PEOE over many mols with per-BCC-type params (fitting/deployment). Returns list of charges."""
    if params is None: params = INIT_PARAMS
    abc=[]; ionX=[]; nHs=[]; ei=[]; ej=[]; sizes=[]; off=0
    for mol in mols:
        atoms=list(mol.GetAtoms()); n=len(atoms); sizes.append(n)
        a_abc,_=_abc_array(mol,params)
        for k,a in enumerate(atoms):
            abc.append(a_abc[k]); ionX.append(IONXH if a.GetAtomicNum()==1 else a_abc[k].sum()); nHs.append(a.GetTotalNumHs())
        for a in atoms:
            i=off+a.GetIdx()
            for nb in a.GetNeighbors(): ei.append(i); ej.append(off+nb.GetIdx())
        off+=n
    N=off; abc=np.array(abc); ionX=np.array(ionX); nHs=np.array(nHs,float)
    ei=np.array(ei,int); ej=np.array(ej,int); hpar=np.array(params["H"])
    charges=np.zeros(N); hChrg=np.zeros(N); hasH=nHs>0; damp=DAMP
    o=0                                                     # seed conjugated formal charges,
    for mol,nsz in zip(mols,sizes):                        # matching peoe_charges_bcc (was missing
        q0=np.zeros(nsz); split_charge_conjugated(mol,q0)  # -> wrong charges for charged/conjugated mols)
        charges[o:o+nsz]=q0; o+=nsz
    for _ in range(n_iter):
        energ=abc[:,0]+charges*(abc[:,1]+abc[:,2]*charges)
        dx=energ[ej]-energ[ei]; sgn=(dx>=0.0).astype(float)
        contrib=dx/(sgn*(ionX[ei]-ionX[ej])+ionX[ej])
        dq=np.bincount(ei,weights=contrib,minlength=N) if len(ei) else np.zeros(N)
        qH=np.where(hasH,hChrg/np.where(hasH,nHs,1.0),0.0); enrH=hpar[0]+qH*(hpar[1]+hpar[2]*qH)
        dxH=enrH-energ; sgnH=(dxH>=0.0).astype(float); dqH=dxH/(sgnH*(ionX-IONXH)+IONXH)
        dq=dq+np.where(hasH,nHs*dqH,0.0); hChrg=hChrg-np.where(hasH,nHs*dqH*damp,0.0)
        charges=charges+damp*dq; damp*=DAMP_SCALE
    out=[]; off=0
    for n in sizes: out.append(charges[off:off+n]); off+=n
    return out

if __name__ == "__main__":
    import collections
    tests = {"aspirin":"CC(=O)Oc1ccccc1C(=O)O","caffeine":"CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
             "sulfamethoxazole":"Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1","phosphate":"COP(=O)(OC)OC",
             "nitrobenzene":"O=[N+]([O-])c1ccccc1","glycine":"NCC(=O)O","pyridine":"c1ccncc1",
             "boronic":"OB(O)c1ccccc1","selenophene":"c1cc[se]c1","fluorobenzene":"Fc1ccccc1CF"}
    print("BCC atom typing on a stress set:\n")
    seen = collections.Counter()
    for nm, smi in tests.items():
        m = Chem.AddHs(Chem.MolFromSmiles(smi)); q, hq, types = peoe_charges_bcc(m, return_types=True)
        for t in types: seen[t]+=1
        heavy = [(a.GetSymbol(), types[a.GetIdx()], round(float(q[a.GetIdx()]),2))
                 for a in m.GetAtoms() if a.GetAtomicNum()>1]
        print(f"  {nm:16} " + "  ".join(f"{s}:{t}={qq:+.2f}" for s,t,qq in heavy[:7]))
    ntypes = len([t for t in seen if t!="H"])
    print(f"\ndistinct atom types seen: {len(seen)}  (types+counts: {dict(seen.most_common())})")
