"""Refit ePEOP-BCC (PEOE with one (a,b,c) per AM1-BCC atom type) to the cached AM1-BCC references."""
import json, pickle, sys, time
import numpy as np
sys.path[:0] = ["/path/to/9add_challenge", "/path/to/mlxmolkit"]
import fit_epeop_bcc as F
W = "/path/to/work"
refs = pickle.load(open("outputs/epeop_bcc_refs.pkl", "rb"))
t = time.time()
types_list, Pf, pred, tgt, hd, hds, ct = F.fit(refs)
print(f"fit {time.time()-t:.0f}s  in-sample MAE {np.abs(pred-tgt).mean():.4f}  5-fold held-out {hd:.4f} +/- {hds:.4f}", flush=True)
TI = F.concat(refs, types_list)[0]
lb, ub = np.array([2., 2., -6.]), np.array([34., 24., 9.])
rows = []
for i, tname in enumerate(types_list):
    m = TI == i
    if m.sum() < 8 or tname == "X": continue
    at = int(((np.abs(Pf[i] - lb) < 1e-3) | (np.abs(Pf[i] - ub) < 1e-3)).sum())
    rows.append((tname, int(m.sum()), float(tgt[m].mean()), float(np.abs(pred[m] - tgt[m]).mean()), at, [round(float(v), 3) for v in Pf[i]]))
for r in sorted(rows, key=lambda r: -r[3])[:14]: print(r)
print("fitted types", len(rows), "params on a bound", sum(r[4] for r in rows), "of", 3 * len(rows))
json.dump(dict(types=types_list, params=Pf.tolist(), heldout=hd, heldout_sd=hds, in_sample=float(np.abs(pred - tgt).mean()),
               per_type=rows), open(f"{W}/epeop_bcc_refit.json", "w"))
