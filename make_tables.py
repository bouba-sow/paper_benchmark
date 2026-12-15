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

# ---------------- matched (user 2026-12-15): one column per outcome, one row per attention type and its interaction with BabyLM (fx_type fits),
# plus the memory coefficient of the fx_cls fit (one indicator for the three mechanisms). Stars: Holm within each fit.
w = pd.read_csv(S / "wrapup/coef_main.csv")
COLS = []   # (fx_type frame, fx_cls frame, axis)
for ax in ("reading", "brain"): COLS.append((w[w.level == "fx_type"], w[w.level == "fx_cls"], ax))
for k in ("dlt", "freq"):
    c = pd.read_csv(S / f"wrapup/bins/{k}/coef_bins.csv"); c = c[(c.outcome == "score") & (c.threshold == 250)]
    for ax in ("easy-easy", "any-hard"): COLS.append((c[c.level == "fx_type"], c[c.level == "fx_cls"], ax))
m = pd.read_csv(H / "data/md_rank_coef.csv")
for ax in ("lang", "md"): COLS.append((m[m.level == "fx_type"], m[m.level == "fx_cls"], ax))
tw2 = tw.copy(); tw2["term"] = tw2.term.replace({"memory": "Memory", "data": "Data", "memory:data": "Memory:Data", "log_params": "log_size"})
for ax in ("Behavior", "Brain"): COLS.append((tw2[(tw2.fit == "matched_type") & (tw2.axis == ax)].replace({"data:babylm": "data:babylm"}), tw2[(tw2.fit == "matched") & (tw2.axis == ax)], ax))
COLS = [(holm(ft[ft.axis == ax], "axis", "log_size"), holm(fc[fc.axis == ax], "axis", "log_size"), ax) for ft, fc, ax in COLS]
def c2(r):   # coefficient with stars on one line, SE below
    if r is None: return "--", ""
    return f"${num(r.beta)}{star(r.ph)}$", f"({f'{r.se:.3f}'.replace('0.', '.', 1)})"
ROWS = [("ALiBi", "alibi"), ("Forgetting gate", "forgetting"), ("Stick-breaking", "stickbreaking"), ("BabyLM", "data:babylm"),
        (None, "Interaction with BabyLM"), ("\\quad ALiBi", "alibi:data:babylm"), ("\\quad Forgetting gate", "forgetting:data:babylm"),
        ("\\quad Stick-breaking", "stickbreaking:data:babylm"), ("$\\log_{10}$ params", "log_size")]
out = []
for lab, t in ROWS:
    if lab is None: out.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\textit{{{t}}}}} \\"); continue
    cs = [c2(get(ft, t)) for ft, fc, ax in COLS]
    out += [f"{lab} & " + " & ".join(a for a, _ in cs) + r" \\", " & " + " & ".join(b for _, b in cs) + r" \\[2pt]"]
cs = [c2(get(fc, "Memory")) for ft, fc, ax in COLS]
out += [r"\midrule", "Memory$^{\\dagger}$ & " + " & ".join(a for a, _ in cs) + r" \\", " & " + " & ".join(b for _, b in cs) + r" \\"]
(H / "matched_table.tex").write_text("\n".join(out) + "\n"); print("\n".join(out))
for ft, fc, ax in COLS: print(ax, int(ft.n_models.iloc[0]) if "n_models" in ft else "", ft.n_measures.iloc[0] if "n_measures" in ft else "")
