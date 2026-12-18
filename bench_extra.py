"""Consistency analyses of the benchmark (Appendix "Consistency of the benchmark"), from data/own_bench_seedmean.csv (104 models) and
reports/suite/report/own_report/own_bench.csv (single networks, for seed variability). Writes family_table.tex, type_table.tex,
figures/fig_agreement.pdf and prints every number quoted in the text. Slopes are in SD units: scores z-scored across models within dataset."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, linregress, binomtest
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
import statsmodels.formula.api as smf
H = Path(__file__).resolve().parent; ROOT = H.parent
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
B = pd.read_csv(H / "data/own_bench_seedmean.csv")
B = B[~((B.dataset == "lpp_fmri") & B.model_id.str.startswith("mistralai/Ministral-3"))]
B["axis"] = B.modality.map({"behavioral": "reading", "neural": "brain"}); B["lp"] = np.log10(B.n_params)
B["z"] = B.groupby("dataset").score_norm.transform(lambda x: (x - x.mean()) / x.std())
UN = B.drop_duplicates("dataset").set_index("dataset").axis
NAME = {"brown_spr": "Brown, SPR", "dundee_fp": "Dundee, first pass", "dundee_gp": "Dundee, go-past", "dundee_tt": "Dundee, total",
        "geco": "GECO, first pass", "geco_gp": "GECO, go-past", "meco": "MECO, first pass", "meco_gp": "MECO, go-past", "meco_sp": "MECO, total",
        "naturalstories_spr": "Natural Stories, SPR", "onestop_fp": "OneStop, first pass", "onestop_gp": "OneStop, go-past", "onestop_sp": "OneStop, total",
        "provo": "Provo, first pass", "provo_gp": "Provo, go-past", "provo_sp": "Provo, total", "ucl_reading": "UCL, SPR",
        "zuco_reading": "ZuCo, normal reading", "zuco_reading_sr": "ZuCo, sentiment task", "zuco_reading_tsr": "ZuCo, relation task",
        "broderick": "Broderick, EEG", "lpp_fmri": "Le Petit Prince, fMRI", "megmasc": "MEG-MASC, MEG", "ns_fmri": "Natural Stories, fMRI",
        "pereira_fmri": "Pereira, fMRI", "podcast_ieeg": "Podcast, ECoG", "szewczyk_f2007": "Federmeier 2007, N400",
        "szewczyk_h2019": "Hubbard 2019, N400", "tuckute_fmri": "Tuckute, fMRI"}

# ------------------------------------------------------------------ 1. scaling within series (family; for our models attention type x corpus)
B["series"] = B.lineage + "|" + B.group
SER = {"pythia": "Pythia", "opt": "OPT", "gpt2": "GPT-2", "gptneo": "GPT-Neo, GPT-J, GPT-NeoX", "llama32": "Llama 3.1 and 3.2", "mistral": "Ministral 3", "olmo2": "OLMo 2", "qwen3": "Qwen3",
       "mamba": "Mamba", "mamba2": "Mamba-2", "rwkv4": "RWKV-4", "bloom": "BLOOM", "attnc_vanilla": "Ours, standard", "attnc_alibi": "Ours, ALiBi",
       "attnc_forgetting": "Ours, forgetting gate", "attnc_stickbreaking": "Ours, stick-breaking",
       "attnc_noisy": "Ours, noisy attention", "attnc_ngram": "Ours, hard window"}
def fmt_n(v): return f"{v / 1e9:.1f}B".replace(".0B", "B") if v >= 1e9 else f"{v / 1e6:.0f}M"
rows = []
for s, g in B.groupby("series"):
    m = g.drop_duplicates("model_id")
    if m.lp.round(2).nunique() < 3: continue
    r = dict(series=s, lineage=s.split("|")[0], corpus=("BabyLM" if "BabyLM" in s.split("|")[1] else "Pile") if s.startswith("attnc") else "", n=len(m), lo=m.n_params.min(), hi=m.n_params.max())
    for a in ("reading", "brain"):
        sl = np.array([linregress(q.lp, q.z).slope for _, q in g[g.axis == a].groupby("dataset") if q.lp.round(2).nunique() >= 3])
        r.update({f"{a}_k": len(sl), f"{a}_exp": int((sl < 0).sum() if a == "reading" else (sl > 0).sum()), f"{a}_slope": sl.mean()})
    rows.append(r)
W = pd.DataFrame(rows); W["own"] = W.series.str.startswith("attnc"); W = W.sort_values(["own", "hi"], ascending=[True, False])
print(W.drop(columns=["series"]).round(3).to_string(index=False))
for a in ("reading", "brain"):
    e = (W[f"{a}_slope"] < 0) if a == "reading" else (W[f"{a}_slope"] > 0)
    print(f"{a}: series with expected sign {e.sum()}/{len(W)} (sign test p={binomtest(int(e.sum()), len(W)).pvalue:.2g}); public {e[~W.own].sum()}/{(~W.own).sum()}, ours {e[W.own].sum()}/{W.own.sum()}; "
          f"series x dataset slopes {W[f'{a}_exp'].sum()}/{W[f'{a}_k'].sum()}")
    d = B[B.series.isin(W.series) & (B.axis == a)].copy(); k = d.series + "#" + d.dataset
    d["lpc"] = d.lp - d.groupby(k).lp.transform("mean"); d["zc"] = d.z - d.groupby(k).z.transform("mean")
    m = smf.ols("zc ~ lpc - 1", d).fit(cov_type="cluster", cov_kwds={"groups": d.model_id.astype("category").cat.codes}); ci = m.conf_int().loc["lpc"]
    al = B[B.axis == a]; print(f"   pooled within-series slope {m.params.lpc:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] SD per decade, {d.model_id.nunique()} models; across all models {linregress(al.lp, al.z).slope:+.2f}")
L = []
for own, g in W.groupby("own"):
    L.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{'Our models' if own else 'Public families'}}}}}\\")
    for r in g.itertuples():
        nm = SER[r.lineage] + (f" ({r.corpus})" if r.corpus else "")
        L.append(f"{nm} & {r.n} & {fmt_n(r.lo)}--{fmt_n(r.hi)} & {r.reading_exp}/{r.reading_k} & ${r.reading_slope:+.2f}$ & {r.brain_exp}/{r.brain_k} & ${r.brain_slope:+.2f}$\\\\")
    L.append(r"\addlinespace")
(H / "family_table.tex").write_text("\n".join(L[:-1]).replace("{6}", "{7}") + "\n")

# ------------------------------------------------------------------ 2. agreement between datasets
P = B.pivot_table(index="model_id", columns="dataset", values="score_norm"); R = P.corr(method="spearman", min_periods=50)
lp = B.drop_duplicates("model_id").set_index("model_id").lp.reindex(P.index)
def resid(c):
    ok = c.notna(); x = lp[ok].rank(); y = c[ok].rank(); out = pd.Series(np.nan, index=c.index); out[ok] = y - np.polyval(np.polyfit(x, y, 1), x); return out
Rp = P.apply(resid).corr(min_periods=50)
rd = [u for u in R.columns if UN[u] == "reading"]; br = [u for u in R.columns if UN[u] == "brain"]; iu = lambda X: X.values[np.triu_indices(len(X), 1)]
for lab, M in (("raw", R), ("size partialled", Rp)):
    print(f"{lab}: reading-reading median {np.median(iu(M.loc[rd, rd])):+.2f} (n={len(iu(M.loc[rd, rd]))}), brain-brain {np.median(iu(M.loc[br, br])):+.2f} (n={len(iu(M.loc[br, br]))}), "
          f"reading-brain {np.median(M.loc[rd, br].values):+.2f} (share<0 {np.mean(M.loc[rd, br].values < 0):.2f})")
own = pd.Series({u: R.loc[u, [v for v in (rd if UN[u] == "reading" else br) if v != u]].mean() for u in R.columns})
print("mean correlation with the other datasets of the same kind:\n", own.sort_values().round(2).to_string())
Z = linkage(P.rank().fillna(P.rank().mean()).T.values, "average", metric="correlation"); cl = pd.Series(fcluster(Z, 2, "maxclust"), index=P.columns)
print("two clusters:", {c: [u for u in cl[cl == c].index] for c in (1, 2)})
order = []
for blk in (rd, br):
    o = leaves_list(linkage(R.loc[blk, blk].values, "average")); order += [blk[i] for i in o]
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(6.6, 5.9)); im = ax.imshow(R.loc[order, order].values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(order))); ax.set_yticks(range(len(order))); ax.set_xticklabels([NAME[u] for u in order], rotation=90, fontsize=6); ax.set_yticklabels([NAME[u] for u in order], fontsize=6)
ax.axhline(len(rd) - .5, color="k", lw=1); ax.axvline(len(rd) - .5, color="k", lw=1); ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.02); cb.set_label("Spearman correlation between model rankings", fontsize=7)
fig.tight_layout(); fig.savefig(H / "figures/fig_agreement.pdf"); fig.savefig(H / "figures/fig_agreement.png", dpi=110); plt.close(fig)

# ------------------------------------------------------------------ 3. measure type / recording method
TYPE = {"brown_spr": "Self-paced reading", "naturalstories_spr": "Self-paced reading", "ucl_reading": "Self-paced reading", "dundee_fp": "First pass", "geco": "First pass", "meco": "First pass",
        "onestop_fp": "First pass", "provo": "First pass", "dundee_gp": "Go-past", "geco_gp": "Go-past", "meco_gp": "Go-past", "onestop_gp": "Go-past", "provo_gp": "Go-past",
        "dundee_tt": "Total time", "meco_sp": "Total time", "onestop_sp": "Total time", "provo_sp": "Total time",
        "zuco_reading": "Total time, ZuCo", "zuco_reading_sr": "Total time, ZuCo", "zuco_reading_tsr": "Total time, ZuCo",
        "broderick": "EEG and MEG, stories", "megmasc": "EEG and MEG, stories", "podcast_ieeg": "ECoG", "szewczyk_f2007": "N400", "szewczyk_h2019": "N400",
        "lpp_fmri": "fMRI, stories", "ns_fmri": "fMRI, stories", "pereira_fmri": "fMRI, sentences", "tuckute_fmri": "fMRI, sentences"}
U = pd.DataFrame([dict(unit=d, axis=UN[d], type=TYPE[d], rho=spearmanr(g.lp, g.score_norm).statistic, slope=linregress(g.lp, g.z).slope) for d, g in B.groupby("dataset")])
T = U.groupby(["axis", "type"]).agg(n=("unit", "size"), rho=("rho", "mean"), lo=("rho", "min"), hi=("rho", "max"), slope=("slope", "mean")).reset_index()
ORD = ["First pass", "Go-past", "Self-paced reading", "Total time", "Total time, ZuCo", "ECoG", "EEG and MEG, stories", "fMRI, sentences", "fMRI, stories", "N400"]
T = T.set_index("type").loc[ORD].reset_index(); print(T.round(2).to_string(index=False)); u = U.set_index("unit").rho
print("first pass vs total, same corpus:", {c: (round(u[a], 2), round(u[b], 2)) for c, a, b in (("dundee", "dundee_fp", "dundee_tt"), ("meco", "meco", "meco_sp"), ("onestop", "onestop_fp", "onestop_sp"), ("provo", "provo", "provo_sp"))})
L = []
for a, ttl in (("reading", "Reading times"), ("brain", "Brain recordings")):
    L.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{ttl}}}}}\\")
    for r in T[T.axis == a].itertuples():
        rng = f"${r.lo:+.2f}$ to ${r.hi:+.2f}$" if r.n > 1 else "--"
        L.append(f"{r.type} & {r.n} & ${r.rho:+.2f}$ & {rng} & ${r.slope:+.2f}$\\\\")
    L.append(r"\addlinespace")
(H / "type_table.tex").write_text("\n".join(L[:-1]) + "\n")

# ------------------------------------------------------------------ 4. reliability
O = pd.read_csv(ROOT / "reports/suite/report/own_report/own_bench_all.csv"); O = O[O.family == "attnc"].copy(); O["axis"] = O.modality.map({"behavioral": "reading", "neural": "brain"})
sdu = O.groupby(["dataset", "config"]).score_norm.std().groupby("dataset").median(); ratio = (sdu / B.groupby("dataset").score_norm.std()).rename("ratio")
print(pd.DataFrame({"axis": UN, "ratio": ratio}).groupby("axis").ratio.agg(["min", "median", "max"]).round(2).to_string()); print(ratio.sort_values().tail(4).round(2).to_dict())
sdc = O.groupby(["config", "model_id", "axis"]).score_norm.median().unstack("axis").groupby("config").std().median()
C = B.groupby(["model_id", "axis"]).score_norm.median().unstack("axis"); C.loc[C.index.str.startswith("mistralai/Ministral-3"), "brain"] = np.nan
rng = np.random.default_rng(0)
for a in ("reading", "brain"):
    v = C[a].dropna().values; d = np.abs(v[:, None] - v[None, :])[np.triu_indices(len(v), 1)]; mdd = 1.96 * np.sqrt(2) * sdc[a]
    Pa = P[rd if a == "reading" else br].dropna(); full = Pa.median(axis=1); loo = [spearmanr(full, Pa.drop(columns=c).median(axis=1)).statistic for c in Pa.columns]
    hs = []
    for _ in range(2000):
        cols = rng.permutation(Pa.columns); h = len(cols) // 2; hs.append(spearmanr(Pa[cols[:h]].median(axis=1), Pa[cols[h:]].median(axis=1)).statistic)
    Za = (Pa - Pa.mean()) / Pa.std(); k = Pa.shape[1]; rb = iu(Za.corr()).mean(); mz = Za.mean(axis=1); l = lp.reindex(Pa.index)
    print(f"{a}: seed SD of composite {sdc[a]:.4f}; difference resolvable between two networks {mdd:.3f}; share of model pairs beyond {np.mean(d > mdd):.2f}; leave-one-dataset-out rho min {min(loo):.2f} median {np.median(loo):.2f}; "
          f"half-split rho median {np.median(hs):.2f}; Cronbach alpha {k * rb / (1 + (k - 1) * rb):.2f}; median vs mean-z composite rho {spearmanr(full, mz).statistic:.2f}; rho with size: median {spearmanr(l, full).statistic:+.2f}, mean z {spearmanr(l, mz).statistic:+.2f}")
