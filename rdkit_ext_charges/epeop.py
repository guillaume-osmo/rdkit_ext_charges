"""Gasteiger-Marsili PEOE (Partial Equalization of Orbital Electronegativity), faithful Python reimpl of
RDKit's Code/GraphMol/PartialCharges/GasteigerCharges.cpp, with HOOKS to EXTEND to atom types missing /
inaccurate in the original parameterization (P(V) phosphate/phosphonate, Se, As, hypervalent S/halogen...).

Why reimplement: RDKit's (a,b,c) table is hardcoded C++ and P has only sp3/sp2 (a phosphate P falls back to
generic P-sp3, which is wrong). To add new (element,mode) params fitted against Espaloma/AM1-BCC reference
charges we need the algorithm in Python. This file is byte-parity with RDKit on covered atoms (validated in
__main__), so any deviation on a new atom type is the extension, not a reimpl bug.

Electronegativity chi_i = a + b*q + c*q^2 ; ionX_i = a+b+c (cation electronegativity = denominator norm).
12 Jacobi iterations, damp 0.5 *= 0.5/iter, implicit-H handled via IONXH=20.02. splitChargeConjugated first.
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem import HybridizationType as _H

IONXH, DAMP, DAMP_SCALE, EPS = 20.02, 0.5, 0.5, 1e-8

# (element, mode) -> (a, b, c)  — transcribed EXACTLY from GasteigerParams.cpp (default + additional)
PEOE_PARAMS = {
    ("H","*"):(7.17,6.24,-0.56),
    ("C","sp3"):(7.98,9.18,1.88),("C","sp2"):(8.79,9.32,1.51),("C","sp"):(10.39,9.45,0.73),
    ("N","sp3"):(11.54,10.82,1.36),("N","sp2"):(12.87,11.15,0.85),("N","sp"):(15.68,11.7,-0.27),
    ("O","sp3"):(14.18,12.92,1.39),("O","sp2"):(17.07,13.79,0.47),
    ("F","sp3"):(14.66,13.85,2.31),("Cl","sp3"):(11.00,9.69,1.35),
    ("Br","sp3"):(10.08,8.47,1.16),("I","sp3"):(9.9,7.96,0.96),
    ("S","sp3"):(10.14,9.13,1.38),("S","so"):(10.14,9.13,1.38),("S","so2"):(12.00,10.81,1.20),("S","sp2"):(10.88,9.49,1.33),
    ("P","sp3"):(8.90,8.24,0.96),("P","sp2"):(9.665,8.530,0.735),
    ("Si","sp3"):(7.300,6.567,0.657),("Si","sp2"):(7.905,6.748,0.443),("Si","sp"):(9.065,7.027,-0.002),
    ("B","sp3"):(5.980,6.820,1.605),("B","sp2"):(6.420,6.807,1.322),
    ("Be","sp3"):(3.845,6.755,3.165),("Be","sp2"):(4.005,6.725,3.035),
    ("Mg","sp2"):(3.565,5.572,2.197),("Mg","sp3"):(3.300,5.587,2.447),("Mg","sp"):(4.040,5.472,1.823),
    ("Al","sp3"):(5.375,4.953,0.867),("Al","sp2"):(5.795,5.020,0.695),
    ("X","*"):(0.0,0.0,0.0),
}

# ---- EXTENSION: (element,mode) params FITTED to Espaloma (AM1-BCC surrogate) reference charges.
# P(V): firmed up on 496 REAL Papyrus molecules (was hand-curated), 5-fold-CV held-out MAE 0.093 e (vs
# RDKit generic-sp3 fallback 1.18 e). Mode = element + #O-neighbors (po=phosphine oxide, po2=phosphinate,
# po3=phosphonate, po4=phosphate).
PV_FITTED = {
    ("P","po"): (2.00, 2.00, 2.83),
    ("P","po2"):(2.55, 2.00, 2.90),
    ("P","po3"):(2.00, 2.00, 3.16),
    ("P","po4"):(2.00, 2.00, 3.09),
}
# Se (34) & As (33): MISSING entirely from RDKit (-> NaN). Fitted to Espaloma (validated vs GFN2-xTB:
# r=0.97 Se / 0.95 As). Well-sampled modes (Se-sp3 n=19, As-sp3/aso3 n=5) held-out MAE ~0.15 e; modes
# marked PROVISIONAL had only 1 training example (exact-fit, unvalidated — firm up with more data).
SE_AS_FITTED = {
    ("Se","sp3"):(10.86,15.22,6.00),                                  # selenides (119 mols, held-out 0.058 e)
    ("As","aso3"):(11.02,2.00,-3.00),                                 # arsonic acids (23 mols, held-out 0.059 e)
    ("As","sp3"):(9.77, 2.85, 6.00),                                  # arsines
    ("As","aso2"):(7.93, 7.55, 0.62),                                 # arsinic acids
    ("Se","seo"):(8.43,7.28, 0.26),  ("Se","seo2"):(7.42,6.69,-0.12), # PROVISIONAL (n=1)
    ("Se","seo3"):(6.99,7.32,-1.65), ("As","aso4"):(7.07,6.59,-0.09), # PROVISIONAL (n=1)
}
# BORON: RDKit's boron is miscalibrated AND Espaloma UNDER-polarizes it (its AM1-BCC teacher has no boron).
# Fit to PM6 (d-orbital, GPU) — validated by g-xTB — on 63 Papyrus boron mols, held-out MAE 0.048 e. PM6/g-xTB
# agree trigonal boronic-acid B ~+0.55 (sp2) but tetrahedral boronate ~0 (sp3); the earlier Espaloma fit had
# both inverted (sp2 -0.08 / sp3 +0.36). Overrides base B only when extend=True (parity kept for extend=False).
B_FITTED = {("B","sp2"):(2.04,17.88,-3.00), ("B","sp3"):(10.90,2.00,1.03)}
EXTENDED_PARAMS = {**PEOE_PARAMS, **PV_FITTED, **SE_AS_FITTED, **B_FITTED}   # peoe_charges(..., extend=True)

_HYB = {_H.SP3:"sp3", _H.SP2:"sp2", _H.SP:"sp"}

def base_mode(atom):
    """RDKit's EXACT mode assignment (for parity). SP3/SP2/SP by hybridization; S without hybridization by
    O-neighbor count (so/so2); H -> '*'. Returns None for genuinely unassigned (RDKit would throw)."""
    h = atom.GetHybridization()
    if h in _HYB: return _HYB[h]
    z = atom.GetAtomicNum()
    if z == 1: return "*"
    if z == 16:                                                  # S, no hybridization info
        no = sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 8)
        return "so2" if no == 2 else ("so" if no == 1 else "sp3")
    return None

def oxo_mode(atom, base):
    """EXTENSION mode resolver: for hypervalent oxo-centers, return an oxidation-state-aware mode string
    (elem prefix + number of O neighbors) IFF a fitted param exists for it; else fall back to `base`.
    Mirrors RDKit's S so/so2 trick, generalized to P (po/po2/po3/po4), Se, As, etc."""
    z = atom.GetAtomicNum()
    # number of oxygen neighbors (any bond order) — the recognizable oxo signature.
    # ONLY the elements we are ADDING (P/As/Se). S is deliberately EXCLUDED: RDKit already parameterizes
    # sulfur (so/so2 via its own hybridization logic), and reclassifying it here silently broke parity
    # on sulfonamides/sulfones (extend!=base). Restricting to P/As/Se keeps parity exact off the new atoms.
    no = sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 8)
    pref = {15:"po", 33:"aso", 34:"seo"}.get(z)
    if pref and no >= 1:
        return f"{pref}{no}" if no > 1 else pref                 # e.g. P + 4 O-> 'po4'; P + 1 O -> 'po'
    return base

def get_abc(atom, params, use_oxo):
    sym = atom.GetSymbol(); bm = base_mode(atom)
    if use_oxo:
        m = oxo_mode(atom, bm)
        if (sym, m) in params: return params[(sym, m)], m
    if (sym, bm) in params: return params[(sym, bm)], bm
    # missing-element / missing-mode: try any mode for this element (sp3 first), then X (zero) fallback
    for mm in ("sp3","sp2","sp","*"):
        if (sym, mm) in params: return params[(sym, mm)], mm
    return params[("X","*")], "X"

def split_charge_conjugated(mol, charges):
    """Pre-distribute formal charges over same-element atoms in a conjugated system (benzamidine -> 0.5/0.5)."""
    for at in mol.GetAtoms():
        aix = at.GetIdx(); formal = at.GetFormalCharge()
        if abs(formal) > EPS and abs(charges[aix]) < EPS:
            marker = [aix]
            for b1 in at.GetBonds():
                if not b1.GetIsConjugated(): continue
                aax = b1.GetOtherAtomIdx(aix); aat = mol.GetAtomWithIdx(aax)
                for b2 in aat.GetBonds():
                    if b2.GetIdx() == b1.GetIdx() or not b2.GetIsConjugated(): continue
                    yax = b2.GetOtherAtomIdx(aax); yat = mol.GetAtomWithIdx(yax)
                    if at.GetAtomicNum() == yat.GetAtomicNum():
                        formal += yat.GetFormalCharge(); marker.append(yax)
            for mci in marker: charges[mci] = formal / len(marker)

def peoe_charges(mol, n_iter=12, params=None, extend=False, return_modes=False):
    """Faithful Gasteiger PEOE. `extend=True` enables oxidation-state-aware modes (po/po2/...) and, unless
    `params` is given, uses the Espaloma-fitted EXTENDED_PARAMS (P(V) calibrated). `extend=False` is
    byte-parity with RDKit. H may be explicit (atoms) or implicit (via hChrg)."""
    if params is None: params = EXTENDED_PARAMS if extend else PEOE_PARAMS
    atoms = list(mol.GetAtoms()); n = len(atoms)
    abc = np.zeros((n,3)); modes=[]
    for i,at in enumerate(atoms):
        p,m = get_abc(at, params, extend); abc[i]=p; modes.append(m)
    ionX = abc.sum(1).copy()
    for i,at in enumerate(atoms):
        if at.GetAtomicNum()==1: ionX[i]=IONXH
    hpar = np.array(params[("H","*")])
    charges = np.zeros(n); hChrg = np.zeros(n)
    split_charge_conjugated(mol, charges)
    nbrs = [[nb.GetIdx() for nb in at.GetNeighbors()] for at in atoms]
    nHs  = [at.GetTotalNumHs() for at in atoms]
    damp = DAMP
    for _ in range(n_iter):
        energ = abc[:,0] + charges*(abc[:,1] + abc[:,2]*charges)
        newq = charges.copy()
        for i in range(n):
            dq = 0.0
            for j in nbrs[i]:
                dx = energ[j]-energ[i]; sgn = 1 if dx>=0 else 0
                dq += dx / (sgn*(ionX[i]-ionX[j]) + ionX[j])
            if nHs[i] > 0:                                       # implicit H bucket
                qH = hChrg[i]/nHs[i]; enrH = hpar[0]+qH*(hpar[1]+hpar[2]*qH)
                dx = enrH-energ[i]; sgn = 1 if dx>=0 else 0
                dqH = dx/(sgn*(ionX[i]-IONXH)+IONXH)
                dq += nHs[i]*dqH; hChrg[i] -= nHs[i]*dqH*damp
            newq[i] = charges[i] + damp*dq
        charges = newq; damp *= DAMP_SCALE
    return (charges, hChrg, modes) if return_modes else (charges, hChrg)

def peoe_batch(mols, n_iter=12, params=None, extend=True):
    """VECTORIZED PEOE over a LIST of molecules at once (one set of numpy ops via scatter-add) — ~100x
    faster than looping peoe_charges, for fitting/deployment at scale. Skips splitChargeConjugated (assumes
    neutral/near-neutral inputs); for formal-charge cases use peoe_charges. Returns list of charge arrays."""
    if params is None: params = EXTENDED_PARAMS if extend else PEOE_PARAMS
    abc=[]; ionX=[]; nHs=[]; ei=[]; ej=[]; sizes=[]; off=0
    for mol in mols:
        atoms=list(mol.GetAtoms()); n=len(atoms); sizes.append(n)
        for a in atoms:
            p,_=get_abc(a,params,extend); abc.append(p)
            ionX.append(IONXH if a.GetAtomicNum()==1 else p[0]+p[1]+p[2]); nHs.append(a.GetTotalNumHs())
        for a in atoms:
            i=off+a.GetIdx()
            for nb in a.GetNeighbors(): ei.append(i); ej.append(off+nb.GetIdx())
        off+=n
    N=off; abc=np.array(abc); ionX=np.array(ionX); nHs=np.array(nHs,float)
    ei=np.array(ei,int); ej=np.array(ej,int); hpar=np.array(params[("H","*")])
    charges=np.zeros(N); hChrg=np.zeros(N); hasH=nHs>0; damp=DAMP
    for _ in range(n_iter):
        energ=abc[:,0]+charges*(abc[:,1]+abc[:,2]*charges)
        dx=energ[ej]-energ[ei]; sgn=(dx>=0.0).astype(float)
        contrib=dx/(sgn*(ionX[ei]-ionX[ej])+ionX[ej])
        dq=np.bincount(ei,weights=contrib,minlength=N) if len(ei) else np.zeros(N)
        qH=np.where(hasH,hChrg/np.where(hasH,nHs,1.0),0.0)
        enrH=hpar[0]+qH*(hpar[1]+hpar[2]*qH); dxH=enrH-energ; sgnH=(dxH>=0.0).astype(float)
        dqH=dxH/(sgnH*(ionX-IONXH)+IONXH)
        dq=dq+np.where(hasH,nHs*dqH,0.0); hChrg=hChrg-np.where(hasH,nHs*dqH*damp,0.0)
        charges=charges+damp*dq; damp*=DAMP_SCALE
    out=[]; off=0
    for n in sizes: out.append(charges[off:off+n]); off+=n
    return out

# ---------------------------------------------------------------- parity self-test vs RDKit
if __name__ == "__main__":
    from rdkit.Chem import AllChem
    from rdkit.Chem import rdPartialCharges
    tests = ["CC(=O)Oc1ccccc1C(=O)O","c1ccc2c(c1)cccc2","CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # aspirin/naphthalene/caffeine
             "OCC(O)C(O)C(O)C(O)CO","c1ccncc1","CS(=O)(=O)N","O=S(=O)(O)O",              # sorbitol/pyridine/sulfonamide/H2SO4
             "CC(N)C(=O)O","FC(F)(F)c1ccccc1","ClCCl","[NH3+]CC([O-])=O"]                # alanine/PhCF3/DCM/glycine-zwitterion
    print(f"{'SMILES':34s} {'nat':>4} {'maxΔ(heavy)':>12} {'maxΔ(H)':>10}")
    worst=0.0
    for smi in tests:
        for addH in (False, True):
            m = Chem.MolFromSmiles(smi)
            if addH: m = Chem.AddHs(m)
            mr = Chem.Mol(m); rdPartialCharges.ComputeGasteigerCharges(mr, 12, True)
            q_rd = np.array([a.GetDoubleProp("_GasteigerCharge") for a in mr.GetAtoms()])
            hq_rd = np.array([a.GetDoubleProp("_GasteigerHCharge") for a in mr.GetAtoms()])
            q, hq = peoe_charges(m, n_iter=12)
            dh = np.abs(q-q_rd).max(); dH = np.abs(hq-hq_rd).max(); worst=max(worst,dh,dH)
            tag = smi + (" +H" if addH else "")
            print(f"{tag:34s} {m.GetNumAtoms():4d} {dh:12.2e} {dH:10.2e}")
    print(f"\nWORST |Δ| vs RDKit across all = {worst:.2e}   {'PARITY OK' if worst<1e-6 else 'MISMATCH — investigate'}")
