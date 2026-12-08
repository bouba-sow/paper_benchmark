"""Untrained (step0) vs trained (main) Pythia-deduped on the nine benchmark brain datasets, same scores and normalization as the
benchmark (rules of reports/suite/report/new_tables.py: whole-brain units dLL / ceiling; Pereira per passage set / its ceiling,
pair-weighted; Tuckute and N400 median over GROUP units of dLL / unit ceiling; LPP / NS-fMRI language network / its ceiling).
Step0 scores: $SCRATCH/pipeline_state/score/pythia_step0 (family pythia_step0, extracted and scored 2026-12-07/08 with the current
pipeline; the trained Pythia-160M control is scored through the same path and must reproduce the benchmark score: gate).
Writes data/untrained_pythia.csv (dataset, model_id, n_params, revision, score_norm) and prints the size correlations."""
import os as _os; _os.environ.setdefault("NEUROAI_INDEX_EXPERIMENTS", "1")
import os, sys
from pathlib import Path
ROOT = Path("/lustre/fswork/projects/rech/ldh/una68ug/benchmark"); sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scripts.analysis import matched_scale_checkpoints as MC
from scripts.analysis import rdm_regression_neural_summary as NSU
from scripts.figures import rsa_pareto as RP
from scripts.figures.rsa_pareto_wholebrain import CONTINUOUS

S = Path(os.environ["SCRATCH"]); RES = Path(os.environ.get("NEUROAI_RESULTS", S / "results"))
ST = S / "pipeline_state/score/pythia_step0/rsa"; H = Path(__file__).resolve().parent
rows = []
def add(unit, m, rev, v): rows.append(dict(dataset=unit, model_id=m, revision=rev, score_norm=v))
for ds, tag in (("podcast", "_lang"), ("megmasc", ""), ("broderick", "")):
    s = pd.read_csv(ST / f"wholebrain/{ds}/scores{tag}.csv", dtype={"revision": str}); c = pd.read_csv(MC.WBP / ds / f"ceiling{tag}.csv").iloc[0]
    for r in s[s.representation == "wholenet_no0"].itertuples(): add(MC.WB_UNITS[ds], r.model_id, r.revision, r.delta_ll_per_obs / c.dll_ceiling)
p = pd.read_csv(ST / "wholebrain/pereira/scores_lang_control.csv", dtype={"revision": str}); p = p[p.representation == "wholenet_no0"]
c = pd.read_csv(MC.WBP / "pereira/ceiling_lang.csv").set_index("passage_set")
p["dll"], p["w"] = p.delta_ll_per_obs / p.passage_set.map(c.dll_ceiling), p.n_pairs.astype(float)
for (m, rev), g in p.groupby(["model_id", "revision"]): add("pereira_fmri", m, rev, float((g.dll * g.w).sum() / g.w.sum()))
for ds, (sf, cf) in CONTINUOUS.items():
    f = RES / "rsa" / ds / sf.replace(".csv", "_pythia_step0_gate.csv")
    s = pd.read_csv(f, dtype={"revision": str}); cc = pd.read_csv(MC.WBP / ds / cf).set_index("network").loc["lang"]
    for r in s[(s.network == "lang") & (s.representation == "wholenet_no0")].itertuples(): add(MC.WB_UNITS[ds], r.model_id, r.revision, r.delta_ll_per_obs / cc.dll_ceiling)
for ds, unit in MC.SMALL_UNITS.items():
    if unit == "nieuwland": continue
    atlas, kind = RP.NEURAL[ds]; u = NSU.load(ds, ST / "small/pearson_no0", atlas, kind, None)
    u = u[(u.track == "embedding") & u.subject.str.startswith("GROUP")]
    cu, key = RP.unit_ceilings(ds); u = u.merge(cu, on=key, how="inner")
    u["n"] = np.where(u.dll_ceiling > 0, u.delta_ll_per_obs / u.dll_ceiling, np.nan)
    for (m, rev), g in u.groupby(["model_id", "revision"]): add(unit, m, rev, float(g.n.median()))
d = pd.DataFrame(rows)

# gate: the trained Pythia-160M scored through this path = the benchmark score
b = pd.read_csv(ROOT / "reports/suite/report/own_report/own_bench.csv")
ctl = d[(d.model_id == "EleutherAI/pythia-160m-deduped") & (d.revision == "main")].set_index("dataset").score_norm
ref = b[b.model_id == "EleutherAI/pythia-160m-deduped"].set_index("dataset").score_norm.reindex(ctl.index)
print("gate (Pythia-160M main, this path vs benchmark):"); print(pd.DataFrame({"here": ctl, "benchmark": ref, "diff": ctl - ref}).round(6).to_string())
assert np.allclose(ctl, ref, atol=1e-6), "gate failed"

# trained = benchmark scores of Pythia-deduped; untrained = step0 from this path
tr = b[b.model_id.str.match(r"EleutherAI/pythia-[\d.]+[mb]-deduped$") & b.dataset.isin(d.dataset.unique())][["dataset", "model_id", "n_params", "score_norm"]].assign(revision="main")
np_ = tr.drop_duplicates("model_id").set_index("model_id").n_params
un = d[d.revision == "step0"].assign(n_params=lambda x: x.model_id.map(np_))
T = pd.concat([tr, un[tr.columns]]); T.to_csv(H / "data/untrained_pythia.csv", index=False)
out = []
for (ds, rev), g in T.groupby(["dataset", "revision"]):
    r = spearmanr(np.log10(g.n_params), g.score_norm); out.append(dict(dataset=ds, revision=rev, n=len(g), rho=r.statistic, p=r.pvalue, median=g.score_norm.median()))
O = pd.DataFrame(out).pivot(index="dataset", columns="revision", values=["rho", "p", "median", "n"]); print(O.round(3).to_string())
W = T.pivot_table(index=["dataset", "n_params"], columns="revision", values="score_norm"); W["trained_minus_untrained"] = W["main"] - W["step0"]
print(W.round(3).to_string())
print("rho(log params, trained - untrained):", {ds: round(spearmanr(np.log10(g.index.get_level_values(1)), g.trained_minus_untrained).statistic, 2) for ds, g in W.groupby(level=0)})
