"""Regression tables of the draft in the style of the previous paper (coefficient with stars, SE in parentheses).
  pooled_table.tex   released models, independence (reports/suite/report/lanni_report/bench_coefficients_noppl.csv, fixed=md, random=indep)
  matched_table.tex  matched suite (60 models): all datasets (wrapup/coef_main.csv), word classes (wrapup/bins/{dlt,freq}/coef_bins.csv,
                     outcome score, threshold 250), language vs MD network (data/md_rank_coef.csv = wrapup/fit_wrapup.R on the percentile
                     rank of the LPP, NS-fMRI, Pereira and Podcast scores among the matched models; data/md_rank_input.csv built
                     2026-12-07 with LPP + NS-fMRI, rebuilt 2026-12-11 with the four datasets after the Pereira / Podcast MD rescore,
                     $SCRATCH/pipeline_state/md_rescore)."""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; S = H.parent / "reports/suite"
def star(p): return "^{***}" if p < .001 else "^{**}" if p < .01 else "^{*}" if p < .05 else ""
def num(v, d=3):
    s = f"{v:+.{d}f}"; return s.replace("+0.", "+.").replace("-0.", "-.")
def cell(r):
    if r is None: return "--"
    return f"${num(r.beta)}{star(r.p)}$ ({f'{r.se:.3f}'.replace('0.', '.', 1)})"
def holm(d, by, sizeterm):
    """Holm over the constraint/data terms of each fit (size term and derived contrasts excluded); stars use it (user 2026-12-15)."""
    from statsmodels.stats.multitest import multipletests
    d = d.copy(); d["ph"] = d["p"]
    for _, g in d.groupby(by):
        g = g[(g.term != sizeterm) & ~g.term.str.contains(r"\+|Intercept")]
        if len(g): d.loc[g.index, "ph"] = multipletests(g.p.values, method="holm")[1]
    return d
def cellh(r):
    if r is None: return "--"
    return f"${num(r.beta)}{star(r.ph)}$ ({f'{r.se:.3f}'.replace('0.', '.', 1)})"
def get(d, term, **kw):
    q = d[d.term == term]
    for k, v in kw.items(): q = q[q[k] == v]
    assert len(q) <= 1, (term, kw, len(q)); return q.iloc[0] if len(q) else None

# ---------------- pooled
# benchmark with our models in place of the Lanni-ni releases
# seeds of one configuration = one model (user 2026-12-07): fits.R on data/own_bench_seedmean.csv (seedmean.py)
# state-space / recurrent models counted as standard models, no separate indicator (user 2026-12-07): fits.R with SSM=standard
b = pd.read_csv(H / "data/own_bench_seedmean_coefficients_noppl_nossm.csv"); b = b[(b.fixed == "md") & (b.random == "indep")]
T = ["memory", "data", "memory:data", "log_params"]
b = holm(b, "axis", "log_params")
L = [r"\multicolumn{5}{@{}l}{\textit{All datasets \quad (20 reading measures; 9 neural datasets)}} \\"]
for ax, lab in (("Behavior", "Behavior"), ("Brain", "Brain")):
    L.append(f"\\quad {lab} & " + " & ".join(cellh(get(b, t, axis=ax)) for t in T) + r" \\")
# two-dataset control (two_dataset_fits.R -> data/two_dataset_coef.csv): one reading measure and one neural dataset, OLS on seed means
tw = pd.read_csv(H / "data/two_dataset_coef.csv")
tp = holm(tw[tw.fit == "pooled"], "axis", "log_params")
L += [r"\addlinespace", r"\multicolumn{5}{@{}l}{\textit{One dataset on each side}} \\"]
for ax, lab in (("Behavior", "Behavior, Natural Stories SPR"), ("Brain", "Brain, Podcast ECoG")):
    L.append(f"\\quad {lab} & " + " & ".join(cellh(get(tp, t, axis=ax)) for t in T) + r" \\")
n = b.groupby("axis")[["n_models", "n_units"]].first()
(H / "pooled_table.tex").write_text("\n".join(L) + "\n"); print(n.to_string()); print("\n".join(L))

# ---------------- appendix: robustness of the pooled fit (robust_fits.R -> data/robust_coefficients.csv)
r = pd.read_csv(H / "data/robust_coefficients.csv")
LAB = {"base": "As in Table~\\ref{tab:pooled}", "lineage": "Random intercept for model family", "slope": "Random slope of size by dataset",
       "slope_lin": "Both", "public": "Public models only", "le400M": "Models with at most 400M parameters",
       "noabove1": "Without Pereira, Broderick, MEG-MASC"}
R = []
for s, lab in LAB.items():
    q = r[r.spec == s]; nm = int(q.n_models.iloc[0])
    cells = [("--" if (s == "noabove1" and ax == "Behavior") else cell(get(q, t, axis=ax))) for ax in ("Behavior", "Brain") for t in ("memory", "data")]
    R.append(f"{lab} & {nm} & " + " & ".join(cells) + r" \\")
(H / "robust_table.tex").write_text("\n".join(R) + "\n"); print("\n".join(R))

# ---------------- appendix: context use of our models (reports/suite/ns_own/context: ctx_curve.py + analyze.py, Natural Stories text,
# context truncated to the last k words; mean over seeds). s_full: mean word surprisal with full context (nats); k90: words of context
# that give 90% of the full-context benefit; long: surprisal reduction from words more than 32 back. Window-3: hard 3-word window (control).
cs = pd.read_csv(S / "ns_own/context/summary.csv"); cs = cs[cs.cls == "all"]
TYN = {"vanilla_rope": "Standard (RoPE)", "alibi": "ALiBi", "forget": "Forgetting gate", "stickbreaking": "Stick-breaking", "window3": "Window of 3 words (control)"}
CX = []
for corpus, cname in (("pile", "Pile"), ("babylm", "BabyLM")):
    for size in ("27M", "46M", "125M"):
        g = cs[(cs.corpus == corpus) & (cs["size"] == size)]
        first = True
        for t, tn in TYN.items():
            q = g[g.type == t]
            if not len(q): continue
            m = q[["s_full", "k90", "long"]].mean()
            CX.append(f"{cname + ', ' + size if first else ''} & {tn} & {len(q)} & {m.s_full:.2f} & {m.k90:.0f} & {round(m.long, 3) + 0.0:.3f} \\\\"); first = False
        CX.append(r"\addlinespace")
(H / "context_table.tex").write_text("\n".join(CX[:-1]) + "\n")

# ---------------- appendix: untrained (step0) vs trained Pythia-deduped, 9 brain datasets (untrained_pythia.py -> data/untrained_pythia.csv)
from scipy.stats import spearmanr
up = pd.read_csv(H / "data/untrained_pythia.csv")
UN = {"podcast_ieeg": "Podcast, ECoG", "megmasc": "MEG-MASC, MEG", "broderick": "Broderick, EEG", "pereira_fmri": "Pereira, fMRI",
      "tuckute_fmri": "Tuckute, fMRI", "lpp_fmri": "Le Petit Prince, fMRI", "ns_fmri": "Natural Stories, fMRI",
      "szewczyk_f2007": "Federmeier et al. (2007), N400", "szewczyk_h2019": "Hubbard et al. (2019), N400"}
UT = []
for ds, nm in UN.items():
    w = up[up.dataset == ds].pivot_table(index="n_params", columns="revision", values="score_norm"); x = np.log10(w.index.values)
    rho = lambda y: spearmanr(x, y).statistic
    UT.append(f"{nm} & {w['main'].median():.3f} & {w['step0'].median():.3f} & ${rho(w['main']):+.2f}$ & ${rho(w['step0']):+.2f}$ & ${rho(w['main'] - w['step0']):+.2f}$ \\\\")
(H / "untrained_table.tex").write_text("\n".join(UT) + "\n")

# ---------------- appendix: Pereira, sentence vector x context x score (experiments/lin2025_pereira/export_paper.py -> data/lin2025_pereira.csv)
lp = pd.read_csv(H / "data/lin2025_pereira.csv")
LT = []
for r in lp.itertuples():
    lab = {("final word", "passage"): "Final word, passage context (Lin et al.)", ("sentence mean", "passage"): "Sentence mean, passage context",
           ("final word", "alone"): "Final word, sentence alone", ("sentence mean", "alone"): "Sentence mean, sentence alone (benchmark)"}[(r.vec, r.ctx)]
    LT.append(f"{lab} & {r.rsa_share:.2f} & ${r.rsa_rho:+.2f}$ & {r.rsa_pc_share:.2f} & ${r.rsa_pc_rho:+.2f}$ & "
              f"${r.ridge_gain_trained:+.3f}$ / ${r.ridge_gain_untrained:+.3f}$ & ${r.ridge_rho:+.2f}$ \\\\")
(H / "lin_table.tex").write_text("\n".join(LT) + "\n")

# ---------------- appendix: Pereira ridge, folds of passages vs single sentences (experiments/lin2025_pereira/sfold_compare.py -> data/lin2025_folds.csv)
lf = pd.read_csv(H / "data/lin2025_folds.csv"); lf = lf[lf.cond == "best"]
LF = []
for (vec, ctx), lab in ((("final word", "passage"), "Final word, passage context (Lin et al.)"), (("sentence mean", "passage"), "Sentence mean, passage context"),
                        (("final word", "alone"), "Final word, sentence alone"), (("sentence mean", "alone"), "Sentence mean, sentence alone (benchmark)")):
    c = [lf[(lf.vec == vec) & (lf.ctx == ctx) & (lf.folds == f)].iloc[0] for f in ("passage", "sentence")]
    LF.append(f"{lab} & " + " & ".join(f"${q.gain_trained:+.3f}$ / ${q.gain_untrained:+.3f}$ & ${q.rho:+.2f}$" for q in c) + r" \\")
(H / "linfolds_table.tex").write_text("\n".join(LF) + "\n")

# ---------------- matched (user 2026-12-15; five constraint types 2026-12-18): one column per outcome, one row per attention type and its
# interaction with BabyLM (fx_type fits of matched_fits.R -> data/matched_coef.csv), the memory coefficient of the fit on the three soft
# constraints (fx_cls), and the dose terms within noisy attention (lambda step) and the hard window (log2 receptive field).
# Stars: Holm within each fit (p_holm of matched_fits.R).
mc = pd.read_csv(H / "data/matched_coef.csv"); mc["ph"] = mc.p_holm.fillna(mc.p)
COLS = [("main", "reading"), ("main", "brain"), ("dlt", "easy-easy"), ("dlt", "any-hard"), ("freq", "easy-easy"), ("freq", "any-hard"),
        ("md", "lang"), ("md", "md"), ("one", "naturalstories_spr"), ("one", "podcast_ieeg")]
def g2(an, ax, lv, term):
    q = mc[(mc.analysis == an) & (mc.axis == ax) & (mc.level == lv) & (mc.term == term)]
    assert len(q) <= 1; return q.iloc[0] if len(q) else None
def c2(r):   # coefficient with stars on one line, SE below
    if r is None: return "--", ""
    return f"${num(r.beta)}{star(r.ph)}$", f"({f'{r.se:.3f}'.replace('0.', '.', 1)})"
def row(lab, lv, term, last=False):
    cs = [c2(g2(an, ax, lv, term)) for an, ax in COLS]
    return [f"{lab} & " + " & ".join(a for a, _ in cs) + r" \\", " & " + " & ".join(b for _, b in cs) + (r" \\" if last else r" \\[2pt]")]
out = []
for lab, t in (("ALiBi", "alibi"), ("Forgetting gate", "forgetting"), ("Stick-breaking", "stickbreaking"), ("BabyLM", "data:babylm")): out += row(lab, "fx_type", t)
out.append(r"\multicolumn{11}{@{}l}{\textit{Interaction with BabyLM}} \\")
for lab, t in ((r"\quad ALiBi", "alibi:data:babylm"), (r"\quad Forgetting gate", "forgetting:data:babylm"),
               (r"\quad Stick-breaking", "stickbreaking:data:babylm")): out += row(lab, "fx_type", t)
out += row(r"$\log_{10}$ params", "fx_type", "log_size")
out += row(r"All three$^{\dagger}$", "fx_cls", "Memory", last=True)
out.append(r"\midrule"); out.append(r"\multicolumn{11}{@{}l}{\textit{Noisy attention and its standard counterparts (36 models, 108 networks)}} \\")
out += row("Noisy attention", "noisy", "Memory"); out += row(r"\quad $\times$ BabyLM", "noisy", "Memory:Data")
out += row(r"\quad $\times$ size$^{\ddagger}$", "noisy_size", "Memory:ls_c"); out += row(r"\quad per $\lambda$ step$^{\S}$", "dose_noisy", "lam_c", last=True)
out.append(r"\midrule"); out.append(r"\multicolumn{11}{@{}l}{\textit{Hard window and its standard counterparts (12 models, 36 networks)}} \\")
out += row("Hard window", "ngram", "Memory"); out += row(r"\quad $\times$ size$^{\ddagger}$", "ngram_size", "Memory:ls_c")
out += row(r"\quad per doubling$^{\S}$", "dose_ngram", "rf_c", last=True)
(H / "matched_table.tex").write_text("\n".join(out) + "\n"); print("\n".join(out))
print(mc[mc.level.isin(["fx_type", "noisy", "ngram"])].drop_duplicates(["analysis", "axis", "level"])[["analysis", "axis", "level", "n_models", "n_measures", "re"]].to_string())
