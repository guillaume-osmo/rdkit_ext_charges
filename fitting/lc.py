"""Is the pyridinium / thiolate site error data-limited? Train-vs-valid site error and a learning curve."""
import collections
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

W = "/path/to/work"
sys.path.insert(0, W)
import fit_eeem as eeem
import eeem2

KW = dict(pair_mode="key", min_count=50, gamma=0.0, hard_pairs=True, pair2="key")
G = {}


def setup():
    neutral = eeem.load()
    ions = eeem2.load_ions("ion")
    mols = neutral + ions
    base = eeem.load_base()
    full = dict(base)
    for k in {k for m in ions for k in m["keys"]} - set(base):
        t = {7: 16, 8: 22, 16: 33}[k[0]] if k[1] in (150, 151, 250) else ({7: 11, 8: 21, 16: 31}.get(k[0], 1) if k[1] in (100, 200) else k[1] % 100)
        full[k] = base[(k[0], t)]
    G.update(mols=mols, full=full)


def site_err(model, x, idx):
    """per class: (n site atoms, MAE on site atoms)"""
    e = collections.defaultdict(list)
    for i in idx:
        m = G["mols"][i]
        q = model.solve(model.prep[i], x, jac=False)[0]
        e[m["cls"]].extend(np.abs(q - m["y"])[m["site"]])
    return {c: (len(v), float(np.mean(v))) for c, v in e.items()}


def run(job):
    cls, frac, seed = job
    if not G:
        setup()
    mols = G["mols"]
    S = lambda s: [i for i, m in enumerate(mols) if m["split"] == s]
    tr_n, tr_i, va_i = S("train"), S("ion_train"), S("ion_valid")
    rng = random.Random(seed)
    mine = [i for i in tr_i if mols[i]["cls"] == cls]
    keep = set(rng.sample(mine, int(round(frac * len(mine)))))
    tr_i2 = [i for i in tr_i if mols[i]["cls"] != cls or i in keep]
    model = eeem.Model(mols, tr_n + tr_i2, **KW)
    x = model.fit(model.x0(G["full"]), tr_n + tr_i2, 80, log=lambda s: None)
    tr = site_err(model, x, [i for i in tr_i2 if mols[i]["cls"] == cls]).get(cls, (0, float("nan")))
    va = site_err(model, x, va_i)[cls]
    return dict(cls=cls, frac=frac, seed=seed, n_train_ions=len(keep), train_site=tr[1], valid_site=va[1], n_valid_sites=va[0])


if __name__ == "__main__":
    jobs = [(c, f, sd) for c in ("dithiocarboxylate", "thiocarboxylate", "thiolate", "pyridinium", "carboxylate")
            for f in (0.0, 0.1, 0.25, 0.5, 1.0) for sd in ((1, 2) if 0 < f < 1 else (1,))]
    with ProcessPoolExecutor(5) as ex:
        res = list(ex.map(run, jobs))
    json.dump(res, open(f"{W}/learning_curve.json", "w"), indent=1)
    for r in res:
        print(f"{r['cls']:12s} frac {r['frac']:.2f} seed {r['seed']} train ions {r['n_train_ions']:4d} "
              f"train-site {r['train_site']:.4f} valid-site {r['valid_site']:.4f} (n={r['n_valid_sites']})")
