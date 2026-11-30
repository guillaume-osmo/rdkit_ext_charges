import numpy as np
import pandas as pd

W = "/path/to/work"
pd.set_option("display.width", 220)
df = pd.read_parquet(f"{W}/compare_atoms.parquet")
M = ["gasteiger", "epeop", "eem", "eeem"]


def stats(d):
    out = {}
    for m in M:
        ok = np.isfinite(d[m]) & (d[m].abs() < 5)
        q, y = d[m][ok].values, d.target[ok].values
        s = (q @ y) / (q @ q)  # best single scale factor
        out[m] = dict(coverage=ok.mean(), mae=np.abs(q - y).mean(), mae_scaled=np.abs(s * q - y).mean(),
                      scale=s, r=np.corrcoef(q, y)[0, 1], gt04=(np.abs(q - y) > 0.04).mean())
    return pd.DataFrame(out).T


res = {}
for s, d in df.groupby("set"):
    print(f"\n=== {s}: {d.name.nunique()} molecules, {len(d)} atoms")
    res[s] = stats(d)
    print(res[s].round(4).to_string())
    if s == "ion_valid":
        print("charged-site atoms only:")
        print(stats(d[d.site]).round(4).to_string())
    r = {}
    for el, de in d.groupby("el"):
        if len(de) < 100:
            continue
        st = stats(de)
        r[el] = dict(n=len(de), **{f"mae_{m}": st.loc[m, "mae"] for m in M}, **{f"r_{m}": st.loc[m, "r"] for m in M})
    t = pd.DataFrame(r).T
    t.to_csv(f"{W}/compare_by_element_{s}.csv")
    print(t.round(3).to_string())
pd.concat(res).to_csv(f"{W}/compare_summary.csv")
