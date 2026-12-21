"""Inputs of the matched regressions of the paper (matched_fits.R), five attention constraints (2026-12-18):
ALiBi, forgetting gate, stick-breaking attention, noisy attention (lambda 0 .. 0.1) and the hard window (receptive field 13 / 25 / 49
tokens), each against the standard RoPE Transformer of the same size, corpus, recipe and seed.

Reads reports/suite/report/own_report/{own_fit_input,own_long}.csv (own_build.py, own_bench.py) and the results tree. Writes
  data/matched_input.csv            all datasets: one row per network x dataset (axis reading | brain), score / split-half ceiling
  data/bins/{dlt,freq}/own_fit_input.csv   word classes (reports/suite/wrapup/bins_build.py on the same networks)
  data/md_rank_input.csv            language vs MD network of Pereira, Le Petit Prince, Natural Stories fMRI and Podcast: raw score and
                                    its percentile rank among the matched networks, within dataset and network
Selection = the one of reports/suite/wrapup/fit_wrapup.R: RoPE reference, constrained networks with a RoPE twin of the same training
signature (matched_rope). Run on a compute node (reads $NEUROAI_RESULTS)."""
import glob, importlib.util, os, sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; ROOT = H.parent; S = ROOT / "reports/suite"; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
RES = Path(os.environ.get("NEUROAI_RESULTS", Path(os.environ["SCRATCH"]) / "results"))
O = pd.read_csv(S / "report/own_report/own_fit_input.csv")
L = pd.read_csv(S / "report/own_report/own_long.csv").drop_duplicates("model_key").set_index("model_key").model_id
O = O[O.reference.isna() | (O.reference == "rope")]
# All trained networks with RoPE-era recipes enter (user 2026-12-20): also the fourth seeds of the soft constraints on the Pile
# (no standard network of that seed) and the 125M BabyLM soft networks (schedule differs from the standard one).
O = O.copy()
O["model_id"] = O.key.map(L); assert O.model_id.notna().all()
O.drop(columns="model_id").to_csv(H / "data/matched_input.csv", index=False)   # local paths stay out of the saved tables
M = O.drop_duplicates("key")
print("matched networks:", len(M)); print(M.groupby(["corpus", "size", "ptype"]).key.size().unstack(fill_value=0).to_string())

# ---- word classes: bins_build.py on these networks
sp = importlib.util.spec_from_file_location("bins_build", S / "wrapup/bins_build.py"); BB = importlib.util.module_from_spec(sp); sp.loader.exec_module(BB)
BB.ANALYSES = {k: v for k, v in BB.ANALYSES.items() if k in ("dlt", "freq")}
BB.main(base=O[O.axis == "reading"].copy(), out=H / "data/bins")

# ---- MD network (as make_figs.py, per network instead of per model)
def _wb(net_files, by=()):
    out = []
    for net, pat in net_files:
        d = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(str(RES / pat))))
        d = d[d.representation == "wholenet_no0"].drop_duplicates(["model_id", *by])
        out.append(d.groupby("model_id", as_index=False).delta_ll_per_obs.mean().assign(network=net))
    return pd.concat(out)
SRC = {"pereira": _wb((("lang", "rsa/wholenet/wholebrain/pereira/scores_lang.csv"), ("md", "rsa/wholenet/wholebrain_md/pereira/scores_md_s*of40.csv")), by=("passage_set",)),
       "podcast": _wb((("lang", "rsa/wholenet/wholebrain/podcast/scores_lang.csv"), ("md", "rsa/wholenet/wholebrain/podcast/scores_md_p10.csv")))}
for ds, f in (("lpp", "rsa/lpp/scores_lag5_xrun_md0.1_merged.csv"), ("ns_fmri", "rsa/ns_fmri/scores_lag5_xstory.csv")):
    s = pd.read_csv(RES / f); s = s[s.representation == "wholenet_no0"].drop_duplicates(["network", "model_id"])
    SRC[ds] = s[["model_id", "network", "delta_ll_per_obs"]]
base = M.drop(columns=["axis", "dataset", "score"]); rows = []
for ds, s in SRC.items():
    s = s[s.model_id.isin(set(base.model_id)) & s.network.isin(["lang", "md"])]
    for net, g in s.groupby("network"):
        assert g.model_id.is_unique and len(g) == len(base), (ds, net, len(g), len(base))
        x = base.merge(g[["model_id", "delta_ll_per_obs"]].rename(columns={"delta_ll_per_obs": "raw"}), on="model_id")
        x["axis"], x["dataset"], x["score"] = net, ds, x.raw.rank(pct=True)
        soft = x.ptype.isin(["vanilla", "alibi", "forgetting", "stickbreaking"]) & ~((x.corpus == "babylm") & (x["size"] == "125M"))
        x["score60"] = x.raw.where(soft).rank(pct=True)          # rank among the 60 networks of the three soft constraints (earlier table)
        rows.append(x)
R = pd.concat(rows, ignore_index=True)
old = pd.read_csv(H / "data/md_rank_input.csv") if (H / "data/md_rank_input.csv").exists() else None
if old is not None and "score60" not in old.columns:                          # the table of 2026-12-11 (60 networks): values must be reproduced
    c = old.merge(R, on=["key", "axis", "dataset"], suffixes=("_o", ""))
    print("check vs the 60-network table: rows", len(c), "of", len(old), "| max |raw diff|", float((c.raw - c.raw_o).abs().max()), "| max |rank diff|", float((c.score60 - c.score_o).abs().max()))
    old.to_csv(H / "data/md_rank_input_60.csv", index=False)
R.drop(columns="model_id").to_csv(H / "data/md_rank_input.csv", index=False); print("md rows", len(R), R.groupby(["dataset", "axis"]).key.nunique().to_dict())
