"""Figures and descriptive numbers of the first draft (paperwriting, 2026-12-07). Reads reports/suite/report/lanni_report/bench.csv
(112 benchmark models x 20 reading + 9 brain units, ceiling-normalised scores). Writes figures/fig_scaling.pdf, figures/fig_scaling_{reading,brain}.pdf (per dataset, appendix), figures/fig_pareto.pdf,
units.csv (per-unit ceiling, median score, Spearman with size) and prints the numbers quoted in the text."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, linregress
import re
H = Path(__file__).resolve().parent; ROOT = H.parent
# benchmark = public models + our trained suite (own_bench.csv: bench.csv with every Lanni-ni model removed and our models added; user 2026-12-07)
# seeds of one configuration = one model (user 2026-12-07): data/own_bench_seedmean.csv from seedmean.py (104 models)
B = pd.read_csv(H / "data/own_bench_seedmean.csv")
CFG = pd.read_csv(H / "data/model_to_config.csv").set_index("model_id").config   # trained network -> model (configuration)
B["axis"] = B.modality.map({"behavioral": "reading", "neural": "brain"})
# Ministral-3 on LPP excluded (user 2026-12-07: LPP embeddings extracted without the language-model weights); also in build_base.py for the next rebuild
B = B[~((B.dataset == "lpp_fmri") & B.model_id.str.startswith("mistralai/Ministral-3"))]
GROUPS = {"LLM": ("Standard", "#4c566a", "o"), "Memory-Constrained": ("Memory-constrained", "#d1495b", "s"),
          "BabyLM": ("Data-constrained (BabyLM)", "#2e86ab", "^"), "Constrained-BabyLM": ("Memory- and data-constrained", "#8f5fbf", "D")}
# composite per model and axis = median of the ceiling-normalised scores over units (benchmark convention)
C = B.groupby(["model_id", "axis"]).score_norm.median().unstack("axis")
meta = B.drop_duplicates("model_id").set_index("model_id")[["group", "lineage", "n_params", "memory", "data"]]
C = C.join(meta); C["lp"] = np.log10(C.n_params)
# a median over 8 units is not comparable with one over 9 (unit scales differ), so Ministral-3 has no brain composite
C.loc[C.index.str.startswith("mistralai/Ministral-3"), "brain"] = np.nan
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
out = []
for ax, a, lab in zip(axes, ("reading", "brain"), ("Reading times (20 measures)", "Brain recordings (9 datasets)")):
    q = C.dropna(subset=[a])
    for g, (name, col, mk) in GROUPS.items():
        s = q[q.group == g]; ax.scatter(s.n_params, s[a], s=16, color=col, marker=mk, alpha=.8, lw=0, label=name)
    r = linregress(q.lp, q[a]); xs = np.array([q.lp.min(), q.lp.max()])
    ax.plot(10 ** xs, r.intercept + r.slope * xs, color="k", lw=1)
    rho = spearmanr(q.lp, q[a]); std = q[q.group == "LLM"]; rs = spearmanr(std.lp, std[a]); ls = linregress(std.lp, std[a])
    out.append(dict(axis=a, n=len(q), slope_per_decade=r.slope, r=r.rvalue, spearman=rho.statistic, p=rho.pvalue,
                    n_std=len(std), slope_std=ls.slope, spearman_std=rs.statistic, p_std=rs.pvalue))
    ax.set_xscale("log"); ax.set_xlabel("Parameters"); ax.set_ylabel({"reading": "Behavioral alignment", "brain": "Neural alignment"}[a]); ax.set_title(lab, fontsize=9)
    ax.text(.03, .04 if a == "brain" else .04, f"Spearman $\\rho$ = {rho.statistic:+.2f}", transform=ax.transAxes, fontsize=8)
axes[1].legend(frameon=False, fontsize=7, loc="upper left", handletextpad=.2)
fig.tight_layout(); fig.savefig(H / "figures/fig_scaling.pdf"); plt.close(fig)
print(pd.DataFrame(out).round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(5.6, 3.0)); q = C.dropna(subset=["reading", "brain"])
for g, (name, col, mk) in GROUPS.items():
    s = q[q.group == g]; ax.scatter(s.reading, s.brain, s=10 + 9 * (s.lp - 7), color=col, marker=mk, alpha=.8, lw=0, label=name)
ax.set_xlabel("Reading: median normalized score"); ax.set_ylabel("Brain: median normalized score")
rr = spearmanr(q.reading, q.brain); ax.text(.97, .95, f"$\\rho$ = {rr.statistic:+.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=8)
ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.02, .5), handletextpad=.2)
fig.tight_layout(); fig.savefig(H / "figures/fig_pareto.pdf"); plt.close(fig)
print("reading vs brain composite: rho %.3f p %.2g n %d" % (rr.statistic, rr.pvalue, len(q)))

# per unit: ceiling, median score, Spearman with size (all models; standard LLMs only)
rows = []
for (a, d), g in B.groupby(["axis", "dataset"]):
    lp = np.log10(g.n_params); s = spearmanr(lp, g.score_norm); st = g[g.group == "LLM"]; s2 = spearmanr(np.log10(st.n_params), st.score_norm)
    rows.append(dict(axis=a, unit=d, n_models=len(g), ceiling=g.ceiling.iloc[0], median=g.score_norm.median(), max=g.score_norm.max(),
                     share_above_1=(g.score_norm > 1).mean(), rho_size=s.statistic, p=s.pvalue, rho_size_std=s2.statistic, p_std=s2.pvalue))
U = pd.DataFrame(rows); U.to_csv(H / "units.csv", index=False)
pd.set_option("display.width", 220); print(U.round(4).to_string(index=False))
for a, g in U.groupby("axis"):
    print(a, "units with rho<0 & p<.05:", int(((g.rho_size < 0) & (g.p < .05)).sum()), "rho>0 & p<.05:", int(((g.rho_size > 0) & (g.p < .05)).sum()), "of", len(g),
          "| standard only: neg", int(((g.rho_size_std < 0) & (g.p_std < .05)).sum()), "pos", int(((g.rho_size_std > 0) & (g.p_std < .05)).sum()))
print(C.groupby("group")[["reading", "brain"]].agg(["median", "count"]).round(3).to_string())
print("models", len(C), "with brain", C.brain.notna().sum(), "lineages", C.lineage.nunique(), "params %.3g..%.3g" % (C.n_params.min(), C.n_params.max()))
print(C.sort_values("reading", ascending=False).head(6)[["reading","brain","n_params","group"]].round(3).to_string())
print(C.sort_values("brain", ascending=False).head(6)[["reading","brain","n_params","group"]].round(3).to_string())

# appendix table: one row per unit
NAME = {"brown_spr": "Brown, SPR", "dundee_fp": "Dundee, first pass", "dundee_gp": "Dundee, go-past", "dundee_tt": "Dundee, total",
        "geco": "GECO, first pass", "geco_gp": "GECO, go-past", "meco": "MECO, first pass", "meco_gp": "MECO, go-past", "meco_sp": "MECO, total",
        "naturalstories_spr": "Natural Stories, SPR", "onestop_fp": "OneStop, first pass", "onestop_gp": "OneStop, go-past", "onestop_sp": "OneStop, total",
        "provo": "Provo, first pass", "provo_gp": "Provo, go-past", "provo_sp": "Provo, total", "ucl_reading": "UCL, SPR",
        "zuco_reading": "ZuCo, normal reading", "zuco_reading_sr": "ZuCo, sentiment task", "zuco_reading_tsr": "ZuCo, relation task",
        "broderick": "Broderick, EEG", "lpp_fmri": "Le Petit Prince, fMRI", "megmasc": "MEG-MASC, MEG", "ns_fmri": "Natural Stories, fMRI",
        "pereira_fmri": "Pereira, fMRI", "podcast_ieeg": "Podcast, ECoG", "szewczyk_f2007": "Federmeier et al. (2007), N400",
        "szewczyk_h2019": "Hubbard et al. (2019), N400", "tuckute_fmri": "Tuckute, fMRI"}
def star(p): return "^{*}" if p < .05 else ""
# Holm correction within reading measures and within neural datasets (paper text and Table caption)
from statsmodels.stats.multitest import multipletests
for c in ("p", "p_std"): U[c] = U.groupby("axis")[c].transform(lambda x: multipletests(x, method="holm")[1])
L = []
for a, title in (("reading", "Reading times"), ("brain", "Brain recordings")):
    L.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}}\\")
    for r in U[U.axis == a].itertuples():
        L.append(f"{NAME[r.unit]} & {1000 * r.ceiling:.2f} & {r.median:.2f} & {r.max:.2f} & ${r.rho_size:+.2f}{star(r.p)}$ & ${r.rho_size_std:+.2f}{star(r.p_std)}$\\\\")
    L.append(r"\addlinespace")
(H / "units_table.tex").write_text("\n".join(L[:-1]) + "\n")

# ---- appendix: scaling per dataset (one panel per reading measure / neural dataset); U holds the Holm-corrected p values here
for a, ncol, fn in (("reading", 5, "fig_scaling_reading.pdf"), ("brain", 5, "fig_scaling_brain.pdf")):
    units = [u for u in NAME if u in set(U[U.axis == a].unit)]; nrow = int(np.ceil((len(units) + (a == "brain")) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.4, 1.55 * nrow + .35), squeeze=False)
    for ax in axes.ravel()[len(units):]: ax.axis("off")
    for ax, u in zip(axes.ravel(), units):
        g = B[(B.axis == a) & (B.dataset == u)]; lp = np.log10(g.n_params); u_ = U[(U.axis == a) & (U.unit == u)].iloc[0]
        for gr, (name, col, mk) in GROUPS.items():
            q = g[g.group == gr]; ax.scatter(q.n_params, q.score_norm, s=5, color=col, marker=mk, alpha=.8, lw=0, label=name)
        r = linregress(lp, g.score_norm); xs = np.array([lp.min(), lp.max()]); ax.plot(10 ** xs, r.intercept + r.slope * xs, color="k", lw=.8)
        ax.set_xscale("log"); ax.set_xticks([1e8, 1e10]); ax.tick_params(labelsize=6, length=2, pad=1.5)
        ax.set_title(NAME[u].replace("Federmeier et al. (2007)", "Federmeier 2007").replace("Hubbard et al. (2019)", "Hubbard 2019"), fontsize=6.5, pad=2)
        ax.text(.04, .97 if a == "brain" else .04, f"$\\rho$ = {u_.rho_size:+.2f}" + ("*" if u_.p < .05 else ""), transform=ax.transAxes, fontsize=6,
                va="top" if a == "brain" else "bottom")
    fig.supxlabel("Parameters", fontsize=8, y=.005); fig.supylabel("Normalized score", fontsize=8, x=.005)
    h, l = axes[0, 0].get_legend_handles_labels()
    if a == "brain": axes.ravel()[len(units)].legend(h, l, frameon=False, fontsize=6.5, loc="center", handletextpad=.2, markerscale=2)
    else: fig.legend(h, l, frameon=False, fontsize=6.5, loc="upper center", ncol=4, handletextpad=.2, markerscale=2)
    fig.tight_layout(rect=(.01, .01, 1, .97 if a == "reading" else 1), h_pad=.6, w_pad=.4); fig.savefig(H / "figures" / fn); fig.savefig(H / "figures" / fn.replace(".pdf", ".png"), dpi=110); plt.close(fig)

# ---- own matched suite: reading vs brain composite (ceiling-normalised scores), one marker per configuration (mean over seeds)
O = pd.read_csv(ROOT / "reports/suite/report/own_report/own_fit_input.csv")
print("own_fit_input:", O.key.nunique(), "models; types", sorted(O.type.unique()), "sizes", sorted(O["size"].unique()), "corpora", sorted(O.corpus.unique()))
print(O.drop_duplicates("key").groupby(["type","ptype"]).size().to_string())
O = O[O.type.isin(["vanilla", "alibi", "forget", "stickbreaking"]) & ~O.arch.str.contains("vanilla_nope") & (O.seed <= 3) & ~((O.corpus == "babylm") & (O["size"] == "125M"))]
print("matched models:", O.key.nunique())
OC = O.groupby(["key", "type", "size", "corpus", "axis"]).score.median().unstack("axis").reset_index()
TY = {"vanilla_rope": ("Standard (RoPE)", "#4c566a"), "vanilla": ("Standard (RoPE)", "#4c566a"), "alibi": ("ALiBi", "#257de0"),
      "forget": ("Forgetting gate", "#f47230"), "stickbreaking": ("Stick-breaking", "#00b894")}
MK = {"27M": "o", "46M": "s", "125M": "D"}
fig, ax = plt.subplots(figsize=(5.6, 3.2))
for (t, sz, c), g in OC.groupby(["type", "size", "corpus"]):
    name, col = TY[t]; fill = col if c == "pile" else "none"
    ax.scatter(g.reading, g.brain, s=8, color=col, alpha=.3, lw=0, marker=MK[sz])
    ax.scatter(g.reading.mean(), g.brain.mean(), s=46, facecolors=fill, edgecolors=col, lw=1.4, marker=MK[sz])
from matplotlib.lines import Line2D
hs = [Line2D([], [], marker="o", ls="", color=c, label=n) for n, c in dict(TY.values()).items()]
hs += [Line2D([], [], marker=m, ls="", color="#888888", label=s) for s, m in MK.items()]
hs += [Line2D([], [], marker="o", ls="", color="#888888", label="Pile (filled)"), Line2D([], [], marker="o", ls="", mfc="none", color="#888888", label="BabyLM (open)")]
ax.legend(handles=hs, frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.02, .5))
ax.set_xlabel("Reading: median normalized score"); ax.set_ylabel("Brain: median normalized score")
fig.tight_layout(); fig.savefig(H / "figures/fig_own_pareto.pdf"); plt.close(fig)
print(OC.groupby(["corpus", "size", "type"])[["reading", "brain"]].mean().round(3).to_string())

# ---- sensitivity of the pooled (independence) constraint effects to the Bu et al. standard Transformers in the reference groups
import statsmodels.formula.api as smf
def pooled(D, lab):
    for a in ("reading", "brain"):
        d = D[(D.axis == a) & (D.valid_constraint != False)].copy()
        m = smf.ols("score_norm ~ memory * data + log_params + dataset", d).fit(cov_type="cluster", cov_kwds={"groups": d.model_id.astype("category").cat.codes})
        print(f"{lab:28s} {a:8s} n_models {d.model_id.nunique():3d}  memory {m.params['memory']:+.3f} (p={m.pvalues['memory']:.3f})  data {m.params['data']:+.3f} (p={m.pvalues['data']:.3f})  log_params {m.params['log_params']:+.3f}")
pooled(B, "as coded")
pooled(B[~((B.family == "attnc") & (B.memory == 0))], "without our standard models")
print("our standard models:", B[(B.family == "attnc") & (B.memory == 0)].drop_duplicates("model_id").groupby(["group"]).size().to_dict())

# ---- Figure 2: Pareto fronts, layout of page 2 of "Figures LLM-Human Benchmark.pdf": (A) all datasets, (B) Le Petit Prince fMRI x Natural Stories SPR (Podcast ECoG until 2026-12-23)
PCOL = {"LLM": ("Standard LLM", "#1f77b4"), "Memory-Constrained": ("Memory-Constrained", "#d62728"),
        "Constrained-BabyLM": ("Constrained-BabyLM", "#9467bd"), "BabyLM": ("BabyLM", "#2ca02c")}
def short(m):
    s = m.rstrip("/").split("/")[-1]
    if re.fullmatch(r"[a-z0-9]+:[a-z]+:\d+M", m):                       # our models (configuration set:type:size)
        st, t, z = m.split(":")
        return {"vanilla": "Ours-Standard", "alibi": "Ours-ALiBi", "forget": "Ours-Forgetting", "stickbreaking": "Ours-StickBreaking", "noisy": "Ours-Noisy", "ngram": "Ours-Window"}[t] + "-" + z + ("-BabyLM" if st.startswith("b") else "")
    for a, b in (("babylm-baseline-", "BabyLM-"), ("-longcrawl64-48b", ""), ("-deduped", ""), ("-hf", ""), ("-pile", ""), ("gpt-bert", "GPTBERT"), ("rwkv-4-", "RWKV4-"), ("_", "-")):
        s = s.replace(a, b)
    return s
import matplotlib.patheffects as _pe
HALO = [_pe.withStroke(linewidth=1.6, foreground="white")]          # labels stay legible over the markers
def place_labels(axes_points, fs):
    """Label the Pareto-front points without overlaps: each label takes the first of several offsets whose box clears the
    labels already placed, the legends and the axes border (call after tight_layout, so display coordinates are final)."""
    fig = axes_points[0][0].figure; fig.canvas.draw(); rend = fig.canvas.get_renderer()
    C = [(6, 5, "left"), (6, -10, "left"), (-6, 5, "right"), (-6, -10, "right"), (6, 13, "left"), (6, -18, "left"),
         (-6, 13, "right"), (-6, -18, "right"), (10, 22, "left"), (10, -26, "left"), (-10, 22, "right"), (-10, -26, "right")]
    for ax, F in axes_points:
        taken = [l.get_window_extent(rend) for l in ax.get_children() if isinstance(l, matplotlib.legend.Legend)]
        box = ax.get_window_extent(rend)
        for mid, r in F.iterrows():
            for dx, dy, ha in C:
                t = ax.annotate(short(mid), (r.x, r.y), xytext=(dx, dy), textcoords="offset points", fontsize=fs, ha=ha, va="center", zorder=6, path_effects=HALO)
                bb = t.get_window_extent(rend).expanded(1.03, 1.15)
                if box.contains(bb.x0, bb.y0) and box.contains(bb.x1, bb.y1) and not any(bb.overlaps(o) for o in taken):
                    taken.append(bb); break
                t.remove()
            else:
                t = ax.annotate(short(mid), (r.x, r.y), xytext=C[0][:2], textcoords="offset points", fontsize=fs, ha="left", va="center", zorder=6, path_effects=HALO)
                taken.append(t.get_window_extent(rend))
def front(x, y):
    o = np.argsort(-x.to_numpy()); best = -np.inf; keep = []
    for k in o:
        if y.iloc[k] > best: keep.append(k); best = y.iloc[k]
    return keep
P1 = C.dropna(subset=["reading", "brain"]).rename(columns={"brain": "x", "reading": "y"})
W = B[B.dataset.isin(["lpp_fmri", "naturalstories_spr"])].pivot_table(index="model_id", columns="dataset", values="score_norm")
P2 = W.dropna().rename(columns={"lpp_fmri": "x", "naturalstories_spr": "y"}).join(meta)
plt.rcParams.update({"font.family": "sans-serif", "font.size": 8})
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9)); LAB = []
for ax, P, ttl, let in zip(axes, (P1, P2), ("All Datasets", "Natural Stories & Le Petit Prince"), "AB"):
    sz = 12 + 26 * (np.log10(P.n_params) - 7).clip(lower=0)
    for g, (name, col) in PCOL.items():
        m = P.group == g; ax.scatter(P.x[m], P.y[m], s=sz[m], color=col, alpha=.6, lw=.3, edgecolors="white")
    k = front(P.x, P.y); F = P.iloc[k].sort_values("x")
    ax.plot(F.x, F.y, color="#222222", lw=1.2, zorder=3); ax.scatter(F.x, F.y, s=34, facecolors="none", edgecolors="#111111", lw=1.2, zorder=4)
    LAB.append((ax, F))
    ax.set_xlabel("Neural alignment", fontsize=9); ax.set_ylabel("Behavioral alignment", fontsize=9)
    ax.set_title(ttl, fontsize=10.5, fontweight="bold"); ax.text(-.16, 1.07, let, transform=ax.transAxes, fontsize=14, fontweight="bold")
    ax.set_ylim(top=P.y.max() * 1.12); ax.set_xlim(right=P.x.max() * 1.22)
    print("front", ttl, [short(m) for m in F.index]); print("  n", len(P), "rho", round(spearmanr(P.x, P.y).statistic, 3))
h1 = [Line2D([], [], marker="o", ls="", color=c, label=n, ms=6) for n, c in PCOL.values()]
h2 = [plt.scatter([], [], s=12 + 26 * (e - 7), color="#aaaaaa", label=l) for e, l in ((8, "100M"), (9, "1B"), (10, "10B"))]
fig.legend(handles=h1 + h2, fontsize=7, loc="upper center", ncol=7, frameon=False, columnspacing=1.2, handletextpad=.2)
fig.tight_layout(rect=(0, 0, 1, .93)); place_labels(LAB, 6.3); fig.savefig(H / "figures/fig_pareto_ab.pdf"); fig.savefig(H / "figures/fig_pareto_ab.png", dpi=110); plt.close(fig)

# ---- Figure 3 (page 3 of the figures PDF): where could the constraints help? (A) DLT-hard pairs, (B) rare-word pairs, (C) MD network
import glob, os, re
RES = Path(os.environ.get("NEUROAI_RESULTS", Path(os.environ["SCRATCH"]) / "results"))
M2 = B.drop_duplicates("model_id").set_index("model_id")[["group", "n_params", "memory", "data", "ssm_rnn", "valid_constraint", "log_params"]]
def read_bins(kind, pat="bins_s*.csv"):
    d = pd.concat(pd.read_csv(f) for f in glob.glob(str(RES / kind / "bins" / "*" / pat)))
    c = pd.concat(pd.read_csv(f) for f in glob.glob(str(RES / kind / "ceilings" / "*" / "dlt_ceilings.csv")))
    d = d.merge(c[["dataset", "measure", "bin", "dll_ceiling_refit"]], on=["dataset", "measure", "bin"])
    d["norm"] = d.delta_ll_refit_per_obs / d.dll_ceiling_refit                 # within-bin refit / the bin's own refit ceiling
    d["model_id"] = d.model_id.map(CFG)                                        # seeds -> model: mean over seeds
    d = d[d.model_id.isin(M2.index)]
    return d.groupby(["dataset", "measure", "bin", "model_id"], as_index=False).norm.mean()
DL = read_bins("dlt"); FQ = read_bins("freq")
def podcast_bins(kind):                                                      # language electrodes, proximity confounds, all 161 networks (rerun 2026-12-07)
    p = pd.read_csv(RES / kind / "wholebrain/podcast/bins_wholebrain.csv"); c = pd.read_csv(RES / kind / "wholebrain/podcast/dlt_ceilings_wholebrain.csv").iloc[0]
    out = {}
    for b in ("easy-easy", "any-hard"):
        q = p[p.bin == b].assign(model_id=lambda x: x.model_id.map(CFG)).dropna(subset=["model_id"]).groupby("model_id").delta_ll_per_obs.mean()
        if f"dll_ceiling__{b}" in c.index: ce = c[f"dll_ceiling__{b}"]
        else:                                                              # any-hard ceiling = pair-weighted mean of the two bins that contain a hard word
            w = np.array([c["n_test__easy-hard"], c["n_test__hard-hard"]]); ce = (w * np.array([c["dll_ceiling__easy-hard"], c["dll_ceiling__hard-hard"]])).sum() / w.sum()
        out[b] = q / ce
    return pd.DataFrame(out)
PD, PF = podcast_bins("dlt"), podcast_bins("freq")
# MD network: percentile rank of the raw score within dataset, language network alongside. LPP, NS-fMRI (current since 2026-12-07);
# Pereira (MD atlas) and Podcast (MD electrodes, p >= .1) rescored with the current code on 2026-12-11 ($SCRATCH/pipeline_state/md_rescore)
def _wb(net_files, by=()):                       # whole-brain score tables -> one row per (network, model_id); Pereira: mean over the two passage sets
    out = []
    for net, pat in net_files:
        d = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(str(RES / pat))))
        d = d[d.representation == "wholenet_no0"].drop_duplicates(["model_id", *by])
        out.append(d.groupby("model_id", as_index=False).delta_ll_per_obs.mean().assign(network=net))
    return pd.concat(out)
MD_SRC = {"pereira": _wb((("lang", "rsa/wholenet/wholebrain/pereira/scores_lang.csv"), ("md", "rsa/wholenet/wholebrain_md/pereira/scores_md_s*of40.csv")), by=("passage_set",)),
          "podcast": _wb((("lang", "rsa/wholenet/wholebrain/podcast/scores_lang.csv"), ("md", "rsa/wholenet/wholebrain/podcast/scores_md_p10.csv")))}
md_rows = []
for ds, f in (("lpp", "rsa/lpp/scores_lag5_xrun_md0.1_merged.csv"), ("ns_fmri", "rsa/ns_fmri/scores_lag5_xstory.csv"), ("pereira", None), ("podcast", None)):
    if f is None: s = MD_SRC[ds]
    else: s = pd.read_csv(RES / f); s = s[s.representation == "wholenet_no0"].drop_duplicates(["network", "model_id"])
    if ds == "lpp": s = s[~s.model_id.str.startswith("mistralai/Ministral-3")]
    s = s.assign(model_id=s.model_id.map(CFG)); s = s[s.model_id.isin(M2.index)]
    s = s.groupby(["network", "model_id"], as_index=False).delta_ll_per_obs.mean()          # seeds -> model
    for net, g in s.groupby("network"):
        md_rows.append(pd.DataFrame(dict(dataset=ds, network=net, model_id=g.model_id.values, raw=g.delta_ll_per_obs.values, rank=g.delta_ll_per_obs.rank(pct=True).values)))
MD = pd.concat(md_rows)
# Appendix table (md_table.tex): split-half ceilings of the two networks and the agreement of the model rankings on them, per dataset
def _sig(v): return f"{v:.2g}".replace("0.", ".", 1)
_ce = {"lpp": pd.read_csv(RES / "rsa/lpp/ceiling_lag5_xrun_md0.1_merged.csv").set_index("network").dll_ceiling,
       "ns_fmri": pd.read_csv(RES / "rsa/ns_fmri/ceiling_lag5_xstory.csv").set_index("network").dll_ceiling}
_pl, _pm = (pd.read_csv(RES / f).set_index("passage_set").dll_ceiling for f in ("rsa/wholenet/wholebrain/pereira/ceiling_lang.csv", "rsa/wholenet/wholebrain_md/pereira/ceiling_md.csv"))
_ceil = {k: (_sig(v["lang"]), _sig(v["md"])) for k, v in _ce.items()}
_ceil["pereira"] = tuple(" / ".join(_sig(c[ps]) for ps in ("243sentences", "384sentences")) for c in (_pl, _pm))
_ceil["podcast"] = tuple(_sig(pd.read_csv(RES / f"rsa/wholenet/wholebrain/podcast/ceiling_{t}.csv").dll_ceiling.iloc[0]) for t in ("lang", "md_p10"))
_rows = []
for ds, lab in (("pereira", "Pereira, fMRI$^{a}$"), ("lpp", "Le Petit Prince, fMRI"), ("ns_fmri", "Natural Stories, fMRI"), ("podcast", "Podcast, ECoG")):
    q = MD[MD.dataset == ds].pivot(index="model_id", columns="network", values="raw").dropna()
    _rows.append(f"{lab} & {MD[MD.dataset == ds].model_id.nunique()} & ${_ceil[ds][0]}$ & ${_ceil[ds][1]}$ & ${q.corr(method='spearman').loc['lang', 'md']:.2f}$ \\\\")
(H / "md_table.tex").write_text("\n".join(_rows) + "\n"); print("md_table.tex:", *_rows, sep="\n")
print("MD models per dataset/network:", MD.groupby(["dataset", "network"]).model_id.nunique().to_dict())
PA = pd.DataFrame({"y": DL[(DL.dataset == "naturalstories") & (DL.bin == "any-hard")].set_index("model_id").norm, "x": PD["any-hard"]}).dropna().join(M2)
PB = pd.DataFrame({"y": FQ[FQ.bin == "any-hard"].groupby("model_id").norm.median(), "x": PF["any-hard"]}).dropna().join(M2)
mdx = MD[MD.network == "md"].groupby("model_id")["rank"].agg(["mean", "size"]); mdx = mdx[mdx["size"] == 4]["mean"]
PC = pd.DataFrame({"y": C.reading, "x": mdx}).dropna().join(M2)
fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.5)); LAB = []
for ax, P, let, ttl, xl in zip(axes, (PA, PB, PC), "ABC", ("Syntactic memory load", "Rare words", "Multiple-demand network"),
                               ("Neural alignment", "Neural alignment", "Neural alignment, MD network\n(mean percentile rank, 4 datasets)")):
    sz = 12 + 26 * (np.log10(P.n_params) - 7).clip(lower=0)
    for g, (name, col) in PCOL.items():
        m = P.group == g; ax.scatter(P.x[m], P.y[m], s=sz[m], color=col, alpha=.6, lw=.3, edgecolors="white")
    k = front(P.x, P.y); F = P.iloc[k].sort_values("x")
    ax.plot(F.x, F.y, color="#222222", lw=1.2, zorder=3); ax.scatter(F.x, F.y, s=34, facecolors="none", edgecolors="#111111", lw=1.2, zorder=4)
    LAB.append((ax, F))
    ax.set_xlabel(xl, fontsize=8.5); ax.set_ylabel("Behavioral alignment", fontsize=8.5); ax.set_title(ttl, fontsize=10, fontweight="bold")
    ax.text(-.2, 1.07, let, transform=ax.transAxes, fontsize=14, fontweight="bold"); ax.set_ylim(top=P.y.max() * 1.12); ax.set_xlim(right=1.0 if let == "C" else P.x.max() * 1.6)   # C is a percentile rank: at most 1
    print("panel", let, "n", len(P), "rho", round(spearmanr(P.x, P.y).statistic, 3), "front", [short(m) for m in F.index])
h1 = [Line2D([], [], marker="o", ls="", color=c, label=n, ms=5) for n, c in PCOL.values()]
fig.legend(handles=h1, fontsize=7.5, loc="upper center", ncol=4, frameon=False, handletextpad=.2)
fig.tight_layout(rect=(0, 0, 1, .93)); place_labels(LAB, 6.3); fig.savefig(H / "figures/fig_where.pdf"); fig.savefig(H / "figures/fig_where.png", dpi=100); plt.close(fig)

def reg(d, y, lab, fe=None):
    d = d[d.valid_constraint != False].dropna(subset=[y]); f = f"{y} ~ memory * data + log_params" + (f" + {fe}" if fe else "")
    kw = dict(cov_type="cluster", cov_kwds={"groups": d.model_id.astype("category").cat.codes}) if fe else dict(cov_type="HC3")
    m = smf.ols(f, d).fit(**kw)
    print(f"{lab:44s} n {d.model_id.nunique():3d}  memory {m.params['memory']:+.3f} (p={m.pvalues['memory']:.3f})  data {m.params['data']:+.3f} (p={m.pvalues['data']:.3f})  log_params {m.params['log_params']:+.3f} (p={m.pvalues['log_params']:.3f})")
J = lambda d: d.join(M2, on="model_id")
ns = DL[DL.dataset == "naturalstories"]
for b in ("any-hard", "easy-easy"): reg(J(ns[ns.bin == b]), "norm", f"reading, Natural Stories DLT {b}")
for b in ("any-hard", "easy-easy"): reg(J(FQ[FQ.bin == b].assign(u=lambda d: d.dataset + "_" + d.measure)), "norm", f"reading, rare {b} (20 measures)", fe="u")
for b in ("any-hard", "easy-easy"): reg(PD[[b]].rename(columns={b: "v"}).join(M2).reset_index(), "v", f"[pre-rerun] Podcast DLT {b}")
for b in ("any-hard", "easy-easy"): reg(PF[[b]].rename(columns={b: "v"}).join(M2).reset_index(), "v", f"[pre-rerun] Podcast rare {b}")
for net in ("md", "lang"): reg(J(MD[MD.network == net].rename(columns={"rank": "rk"})), "rk", f"brain, {net} network rank (LPP, NS-fMRI, Pereira, Podcast)", fe="dataset")
print("NS DLT medians:", ns.groupby("bin").norm.median().round(3).to_dict()); print("rare medians:", FQ.groupby("bin").norm.median().round(3).to_dict())
print("lang vs md rank rho:", {ds: round(spearmanr(*[g.set_index('model_id')['raw'] for _, g in q.groupby('network')][:2]).statistic if False else q.pivot(index='model_id', columns='network', values='raw').corr(method='spearman').iloc[0, 1], 3) for ds, q in MD.groupby("dataset")})
print("MD raw medians:", MD.groupby(["dataset", "network"]).raw.median().round(5).to_dict(), "| share > 0:", MD[MD.network == "md"].groupby("dataset").raw.apply(lambda s: (s > 0).mean()).round(3).to_dict())
