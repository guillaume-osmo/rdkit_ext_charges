"""Local g-xTB runner (same call as the October pipeline)."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem

GXROOT = Path("/path/to/gxtb/xtb-bleed-macos-arm64")
WORK = Path("/path/to/work/gxtb_work")
PT = Chem.GetPeriodicTable()


def run(zs, coords, charge, timeout=600):
    """g-xTB atomic charges, or None on failure."""
    WORK.mkdir(exist_ok=True)
    w = Path(tempfile.mkdtemp(dir=WORK))
    try:
        with open(w / "m.xyz", "w") as fh:
            fh.write(f"{len(zs)}\nm\n")
            for z, c in zip(zs, coords):
                fh.write(f"{PT.GetElementSymbol(int(z))} {c[0]:.10f} {c[1]:.10f} {c[2]:.10f}\n")
        child = dict(os.environ)
        child["XTBPATH"] = str(GXROOT / "share" / "xtb")
        child["DYLD_LIBRARY_PATH"] = str(GXROOT / "lib")
        child["OMP_NUM_THREADS"] = "1"
        p = subprocess.run(
            [str(GXROOT / "bin" / "xtb"), "m.xyz", "--gxtb", "--chrg", str(charge), "--silent"],
            cwd=w, capture_output=True, text=True, timeout=timeout, **{"env": child})
        f = w / "charges"
        if p.returncode != 0 or not f.exists():
            return None
        q = np.loadtxt(f, dtype=float).reshape(-1)
        return q if len(q) == len(zs) and np.isfinite(q).all() else None
    except subprocess.TimeoutExpired:
        return None
    finally:
        shutil.rmtree(w, ignore_errors=True)
