"""Seed-averaged benchmark table for the paper (user 2026-12-07: seeds of one configuration are one model, not several).
Reads reports/suite/report/own_report/own_bench_all.csv (278 trained networks: 80 public + 198 of ours) and writes
data/own_bench_seedmean.csv (113 models: 80 public + 33 of ours).
2026-12-18, five constraint types: the noisy-attention networks (five lambda levels) and the hard-window networks (three window sizes)
enter as ONE model per size and training set (configuration <set>:noisy:<size>, <set>:ngram:<size>): the levels are averaged like
seeds, so that 30 + 9 near-identical configurations do not outweigh the other memory-constrained models in the across-model fits. For our models the score (score_norm, score_full)
and the log perplexity are averaged over the seeds of a configuration within each dataset; model_id becomes the configuration.
Public models have one network per configuration and pass through unchanged. data/model_to_config.csv maps every network to its model.
The pooled regression on this table: Rscript ../reports/suite/report/lanni_report/fits.R data/own_bench_seedmean.csv
data/own_bench_seedmean_coefficients_noppl.csv noppl."""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent
B = pd.read_csv(H.parent / "reports/suite/report/own_report/own_bench_all.csv")
B["config"] = B.config.str.replace(r":noisy_l[0-9.e-]+:", ":noisy:", regex=True).str.replace(r":window\d+:", ":ngram:", regex=True)
assert B.config.notna().all()
# Ministral-3 on LPP excluded, as in make_figs.py (LPP embeddings extracted without the language-model weights); the pooled fits read this table
B = B[~((B.dataset == "lpp_fmri") & B.model_id.str.startswith("mistralai/Ministral-3"))]
B[["model_id", "config"]].drop_duplicates().to_csv(H / "data/model_to_config.csv", index=False)
MEAN = ["score_norm", "score_full", "log_ppl"]
keys = ["config", "dataset"]
agg = {c: ("mean" if c in MEAN else "first") for c in B.columns if c not in keys}
S = B.groupby(keys, as_index=False, sort=False).agg(agg)
S["perplexity"] = 10 ** S.log_ppl if np.allclose(B.log_ppl, np.log10(B.perplexity), equal_nan=True) else np.exp(S.log_ppl)
S["n_seeds"] = B.groupby(keys, sort=False).size().values
S["model_id"] = S.config
S = S[B.columns.tolist() + ["n_seeds"]]
S.to_csv(H / "data/own_bench_seedmean.csv", index=False)
print("networks", B.model_id.nunique(), "-> models", S.model_id.nunique(), "| rows", len(B), "->", len(S))
print(S.drop_duplicates("model_id").groupby(["group", S.drop_duplicates("model_id").family.eq("attnc")]).size().to_string())
