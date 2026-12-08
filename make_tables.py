"""Regression tables of the draft in the style of the previous paper (coefficient with stars, SE in parentheses).
  pooled_table.tex   released models, independence (reports/suite/report/lanni_report/bench_coefficients_noppl.csv, fixed=md, random=indep)
  matched_table.tex  matched suite (60 models): all datasets (wrapup/coef_main.csv), word classes (wrapup/bins/{dlt,freq}/coef_bins.csv,
                     outcome score, threshold 250), language vs MD network (data/md_rank_coef.csv = wrapup/fit_wrapup.R on the percentile
                     rank of the LPP and NS-fMRI scores among the matched models; built 2026-12-07, see data/md_rank_input.csv)."""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; S = H.parent / "reports/suite"
def star(p): return "^{***}" if p < .001 else "^{**}" if p < .01 else "^{*}" if p < .05 else ""
def num(v, d=3):
    s = f"{v:+.{d}f}"; return s.replace("+0.", "+.").replace("-0.", "-.")
def cell(r):
    if r is None: return "--"
    return f"${num(r.beta)}{star(r.p)}$ ({f'{r.se:.3f}'.replace('0.', '.', 1)})"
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
L = []
for ax, lab in (("Behavior", "Behavior"), ("Brain", "Brain")):
    L.append(f"\\quad {lab} & " + " & ".join(cell(get(b, t, axis=ax)) for t in T) + r" \\")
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

# ---------------- matched
w = pd.read_csv(S / "wrapup/coef_main.csv"); w = w[w.level == "fx_cls"]
TT = ["Memory", "Data", "Memory:Data", "log_size"]
def row(lab, d, **kw): return f"\\quad {lab} & " + " & ".join(cell(get(d, t, **kw)) for t in TT) + r" \\"
out = [rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{All datasets \quad ({int(get(w, 'Memory', axis='reading').n_measures)} reading measures; {int(get(w, 'Memory', axis='brain').n_measures)} neural datasets)}}}} \\",
       row("Behavior", w, axis="reading"), row("Brain", w, axis="brain"), r"\addlinespace"]
for k, ttl, easy, hard in (("dlt", "Syntactic memory load", "easy--easy", "any-hard"), ("freq", "Word frequency", "frequent--frequent", "any-rare")):
    c = pd.read_csv(S / f"wrapup/bins/{k}/coef_bins.csv"); c = c[(c.outcome == "score") & (c.threshold == 250) & (c.level == "fx_cls")]
    nm = int(get(c, "Memory", axis="any-hard").n_measures)
    out += [rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{ttl} \quad ({nm} reading measures)}}}} \\", row(f"Behavior, {easy}", c, axis="easy-easy"), row(f"Behavior, {hard}", c, axis="any-hard"), r"\addlinespace"]
    print(k, "measures:", get(c, "Memory", axis="any-hard").measures)
m = pd.read_csv(H / "data/md_rank_coef.csv"); m = m[m.level == "fx_cls"]
out += [r"\multicolumn{5}{@{}l}{\textit{Language vs.\ multiple-demand network \quad (Le Petit Prince, Natural Stories fMRI)}} \\",
        row("Brain, language", m, axis="lang"), row("Brain, MD", m, axis="md")]
(H / "matched_table.tex").write_text("\n".join(out) + "\n"); print("\n".join(out))
print(m[["axis", "term", "beta", "se", "p", "re", "n_models", "singular"]].round(4).to_string(index=False))

# ---------------- appendix: full model table (112 benchmark models), layers and references taken from the previous paper's table where present
import re
B = pd.read_csv(S / "report/own_report/own_bench.csv").drop_duplicates("model_id")
old = (H / "v1_backup/sections/model_table.tex").read_text()
OLD = {}
for line in old.split("\n"):
    m = re.search(r"seqsplit\{([^}]*)\}\}\s*&\s*\\scriptsize\s*([^&]*)&\s*\\scriptsize\s*([^&]*)&\s*\\scriptsize\s*([^&]*)&\s*\\scriptsize\s*(.*?)\s*\\\\", line)
    if m: OLD[m.group(1).replace(r"\_", "_")] = dict(layers=m.group(3).strip(), ref=m.group(5).strip())
FAM = {"gpt2": ("GPT-2", r"\citep{radford2019gpt2}"), "gptneo": ("GPT-Neo/J/NeoX", r"\citep{black2021gptneo}"), "opt": ("OPT", r"\citep{zhang2022opt}"),
       "pythia": ("Pythia", r"\citep{biderman2023pythia}"), "llama32": ("Llama 3.2", ""), "mistral": ("Ministral 3", ""), "olmo2": ("OLMo 2", r"\citep{olmo20252olmo2furious}"),
       "qwen3": ("Qwen3", r"\citep{qwen3}"), "mamba": ("Mamba", r"\citep{gu2024mamba}"), "mamba2": ("Mamba-2", r"\citep{daogu2024transformers}"),
       "rwkv4": ("RWKV-4", r"\citep{peng2023rwkv}"), "fox": ("Forgetting Tr.", r"\citep{lin2025forgetting}"), "bloom": ("BLOOM", r"\citep{workshop2022bloom}"),
       "molm": ("MoLM", r"\citep{shen2023moduleformer}"), "alibi": ("ALiBi", r"\citep{bu2026staticlinearattentionconstraints}"),
       "forgetting": ("Forgetting gate", r"\citep{bu2026staticlinearattentionconstraints}"), "stickbreaking": ("Stick-breaking", r"\citep{bu2026staticlinearattentionconstraints}"),
       "vanilla_transformer": ("Transformer", r"\citep{bu2026staticlinearattentionconstraints}"), "babylm": ("BabyLM", r"\citep{charpentier2025findings}"), "attnc": ("Ours", "this work")}
def fmt_n(v):
    if pd.isna(v): return ""
    return f"{v / 1e9:.1f}B".replace(".0B", "B") if v >= 1e9 else f"{v / 1e6:.0f}M"
def fmt_tok(r):
    if pd.isna(r.train_tokens): return ""
    v = r.train_tokens; s = f"{v / 1e12:.1f}T" if v >= 1e12 else (f"{v / 1e9:.1f}B".replace(".0B", "B") if v < 1e10 else f"{v / 1e9:.0f}B") if v >= 1e9 else f"{v / 1e6:.0f}M"
    return s + ("$^{\\dagger}$" if str(r.train_tokens_estimated).lower() == "true" else "")
tex = lambda s: s.replace("_", r"\_")
rows = []; miss = 0
for g, title in (("LLM", "Standard LLMs"), ("Memory-Constrained", "Memory-Constrained"), ("BabyLM", "BabyLM"), ("Constrained-BabyLM", "Constrained-BabyLM")):
    q = B[B.group == g].copy(); q["fo"] = q.family.map(lambda f: list(FAM).index(f)); q = q.sort_values(["fo", "n_params", "model_id"])
    rows.append(rf"\multicolumn{{6}}{{l}}{{\textbf{{{title}}} ({q.config.nunique()})}} \\" + "\n" + r"\midrule")
    prev = None
    own = q[q.family == "attnc"]; q = q[q.family != "attnc"]
    if len(own):                                                             # our models: one row per configuration, HuggingFace id left empty for now
        nm = {"none": "Standard (RoPE)", "ALiBi": "ALiBi", "Forgetting": "Forgetting gate", "Stick-breaking": "Stick-breaking"}
        for (ct, cfg), g in own.groupby(["ctype", "config"], sort=False):
            sd = sorted(int(re.search(r"_s(\d+)$", m).group(1)) for m in g.model_id); lay = {"27M": 3, "46M": 5, "125M": 13}[cfg.split(":")[-1]]
            rows.append(rf"\scriptsize Ours, {nm[ct]} & \scriptsize (to be released; seeds {sd[0]}--{sd[-1]}) & \scriptsize {fmt_n(g.n_params.iloc[0])} & \scriptsize {lay} & \scriptsize {fmt_tok(g.iloc[0])} & \scriptsize this work " + "\\\\")
        rows.append(r"\midrule")
    for r in q.itertuples():
        if prev is not None and prev != r.family: rows.append(r"\midrule")
        prev = r.family; o = OLD.get(r.model_id, {}); miss += r.model_id not in OLD
        ref = o.get("ref") or FAM[r.family][1]
        rows.append(rf"\scriptsize {FAM[r.family][0]} & \textcolor{{blue}}{{\ttfamily\fontsize{{7.0}}{{8.4}}\selectfont\seqsplit{{{tex(r.model_id)}}}}} & \scriptsize {fmt_n(r.n_params)} & \scriptsize {o.get('layers', '')} & \scriptsize {fmt_tok(r)} & \scriptsize {ref} \\")
    rows.append(r"\midrule")
(H / "model_table_rows.tex").write_text("\n".join(rows[:-1]) + "\n")
print("model table:", len(B), "models;", miss, "not in the old table:", [m for m in B.model_id if m not in OLD][:12])
print(B.group.value_counts().to_dict(), "| models (configurations):", B.groupby("group").config.nunique().to_dict())
