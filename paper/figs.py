"""Figures for the eEEM / ePEOP note. Reads only the persisted per-atom files."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

W = "/path/to/work"
OUT = W + "/paper/"
C = {"eeem": "#2a78d6", "eem": "#eb6834", "epeop": "#1baf7a", "gasteiger": "#eda100"}
LAB = {"eeem": "eEEM (this work)", "eem": "EEM (g-xTB refit)", "epeop": "ePEOP", "gasteiger": "Gasteiger (RDKit)"}
M = ["gasteiger", "epeop", "eem", "eeem"]
SETS = {"ccd_indep": "CCD neutrals\n(independent, 14,873)", "rare_valid": "Rare-atom neutrals\n(held out, 5,507)",
        "ion_valid": "Ions\n(held out, 837)"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#444", "ytick.color": "#444",
                     "axes.labelcolor": "#222", "legend.frameon": False, "pdf.fonttype": 42})
INK = "#222"

df = pd.read_parquet(W + "/compare_atoms.parquet")


def mae(d, m):
    ok = np.isfinite(d[m])
    return float((d[m][ok] - d.target[ok]).abs().mean())


# Fig 1: overall MAE
fig, ax = plt.subplots(figsize=(6.4, 3.1))
w = 0.2
for j, m in enumerate(M):
    v = [mae(df[df.set == s], m) for s in SETS]
    xs = np.arange(len(SETS)) + (j - 1.5) * w
    ax.bar(xs, v, w * 0.9, color=C[m], label=LAB[m])
    for x, y in zip(xs, v):
        ax.text(x, y * 1.06, f"{y:.3f}", ha="center", va="bottom", fontsize=7, color=INK)
ax.set_yscale("log")
ax.set_ylim(0.005, 0.25)
ax.set_xticks(range(len(SETS)), SETS.values())
ax.set_ylabel("mean abs. error vs g-xTB (e)")
ax.grid(axis="y", color="#ddd", lw=0.5)
ax.set_axisbelow(True)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18), fontsize=7.5, handlelength=1.2, columnspacing=1.2)
fig.tight_layout()
fig.savefig(OUT + "fig_overall.pdf")

# Fig 2: per-element EEM -> eEEM
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4), sharex=True)
for ax, s in zip(axes, ["rare_valid", "ccd_indep"]):
    d = df[df.set == s]
    els = [e for e, n in d.el.value_counts().items() if n >= 100]
    r = pd.DataFrame({m: {e: mae(d[d.el == e], m) for e in els} for m in ["eem", "eeem"]}).sort_values("eem")
    y = np.arange(len(r))
    ax.hlines(y, r.eeem, r.eem, color="#bbb", lw=1.5, zorder=1)
    ax.scatter(r.eem, y, s=28, color=C["eem"], label=LAB["eem"], zorder=2, edgecolor="white", lw=0.8)
    ax.scatter(r.eeem, y, s=28, color=C["eeem"], label=LAB["eeem"], zorder=2, edgecolor="white", lw=0.8)
    ax.set_yticks(y, r.index)
    ax.axvline(0.04, color="#999", lw=0.6, ls=":")
    ax.set_title(SETS[s].replace("\n", " "), fontsize=8.5, color=INK)
    ax.set_xlabel("mean abs. error vs g-xTB (e)")
    ax.grid(axis="x", color="#eee", lw=0.5)
    ax.set_axisbelow(True)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=2, loc="upper center", fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(OUT + "fig_elements.pdf")

# Fig 3: ions, charged-site atoms per class
p = pd.read_parquet(W + "/ionpred_i_plain_base.parquet")
q = pd.read_parquet(W + "/ionpred_i_eeem_ion.parquet")
for d in (p, q):
    d["e"] = (d.pred - d.target).abs()
r = pd.DataFrame({"eem": p[p.site].groupby("cls").e.mean(), "eeem": q[q.site].groupby("cls").e.mean()}).sort_values("eem")
r.to_csv(OUT + "ion_site_by_class.csv")
fig, ax = plt.subplots(figsize=(5.2, 3.6))
y = np.arange(len(r))
ax.hlines(y, r.eeem, r.eem, color="#bbb", lw=1.5, zorder=1)
ax.scatter(r.eem, y, s=30, color=C["eem"], label="EEM refitted with ions", zorder=2, edgecolor="white", lw=0.8)
ax.scatter(r.eeem, y, s=30, color=C["eeem"], label="eEEM with ion atom types", zorder=2, edgecolor="white", lw=0.8)
ax.set_yticks(y, [c.replace("_", " ") for c in r.index])
ax.set_xscale("log")
ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("mean abs. error on the charged atoms (e)")
ax.grid(axis="x", color="#eee", lw=0.5)
ax.set_axisbelow(True)
ax.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.4, 1.1))
fig.tight_layout()
fig.savefig(OUT + "fig_ions.pdf")

# Fig 4: per-element Pearson r on the rare-atom set
d = df[df.set == "rare_valid"]
els = ["B", "Si", "P", "S", "As", "Se", "I", "Br", "Cl", "F", "N", "O", "C", "H"]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for j, m in enumerate(M):
    v = []
    for e in els:
        de = d[(d.el == e) & np.isfinite(d[m])]
        v.append(np.corrcoef(de[m], de.target)[0, 1] if len(de) > 50 else np.nan)
    ax.scatter(np.arange(len(els)) + (j - 1.5) * 0.16, v, s=26, color=C[m], label=LAB[m], edgecolor="white", lw=0.7)
ax.set_xticks(range(len(els)), els)
ax.set_ylabel("Pearson r vs g-xTB")
ax.set_ylim(-0.1, 1.03)
ax.grid(axis="y", color="#eee", lw=0.5)
ax.set_axisbelow(True)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=7.5, handletextpad=0.2, columnspacing=1.0)
fig.tight_layout()
fig.savefig(OUT + "fig_corr.pdf")
print("figures written")
