# Robustness of the pooled regression of Table 2 (appendix table tab:robust). Input: data/own_bench_seedmean.csv (seedmean.py).
# Same outcome and fixed effects as Table 2 (memory * data + log10 params, mamba / mamba2 / rwkv4 standard, no perplexity term);
# each row changes one thing: random effects (model family = lineage; by-dataset random slope of size), or the set of models / datasets.
# Run: Rscript robust_fits.R data/own_bench_seedmean.csv data/robust_coefficients.csv   (on a compute node: module load r)
suppressPackageStartupMessages({ library(lme4); library(lmerTest); library(data.table) })
args <- commandArgs(trailingOnly = TRUE)
d0 <- fread(args[1]); d0[, modality := fifelse(modality == "behavioral", "Behavior", "Brain")]
d0 <- d0[is.na(valid_constraint) | as.logical(valid_constraint)]
ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5), check.rankX = "silent.drop.cols")
spec <- list(
  base      = list(sub = function(d) d, re = "(1|dataset) + (1|model_id)"),
  lineage   = list(sub = function(d) d, re = "(1|dataset) + (1|lineage) + (1|model_id)"),
  slope     = list(sub = function(d) d, re = "(1 + log_params|dataset) + (1|model_id)"),
  slope_lin = list(sub = function(d) d, re = "(1 + log_params|dataset) + (1|lineage) + (1|model_id)"),
  public    = list(sub = function(d) d[family != "attnc"], re = "(1|dataset) + (1|model_id)"),
  le400M    = list(sub = function(d) d[n_params <= 4.2e8], re = "(1|dataset) + (1|model_id)"),
  noabove1  = list(sub = function(d) d[!dataset %in% c("pereira_fmri", "broderick", "megmasc")], re = "(1|dataset) + (1|model_id)"),
  # ---- added for the review (2026-12-22): scale of the scores, weight of the corpora, group assignments
  zscore    = list(sub = function(d) d[, score_norm := (score_norm - mean(score_norm)) / sd(score_norm), by = dataset], re = "(1|model_id)"),
  zscore_lin = list(sub = function(d) d[, score_norm := (score_norm - mean(score_norm)) / sd(score_norm), by = dataset], re = "(1|lineage) + (1|model_id)"),
  rank      = list(sub = function(d) d[, score_norm := (frank(score_norm) - .5) / .N, by = dataset], re = "(1|model_id)"),
  hetero    = list(sub = function(d) d, re = "(1|dataset) + (1|model_id)", hetero = TRUE),
  corpus    = list(sub = function(d) d[, .(score_norm = mean(score_norm)), by = .(dataset = corpus, model_id, memory, data, log_params, lineage, family, n_params)],
                   re = "(1|dataset) + (1|model_id)"),
  nobloommolm = list(sub = function(d) d[!family %in% c("bloom", "molm")], re = "(1|dataset) + (1|model_id)"),
  nogptbert = list(sub = function(d) d[!grepl("gpt-bert", model_id)], re = "(1|dataset) + (1|model_id)"))
d0[, corpus := sub("_(fp|gp|sp|tt|sr|tsr|spr)$", "", dataset)]
out <- list()
for (mod in c("Behavior", "Brain")) for (nm in names(spec)) {
  d <- spec[[nm]]$sub(copy(d0[modality == mod & is.finite(score_norm)]))
  d <- copy(d); f <- as.formula(paste("score_norm ~ memory * data + log_params +", spec[[nm]]$re))
  m <- lmer(f, data = d, REML = TRUE, control = ctrl)
  if (isTRUE(spec[[nm]]$hetero)) {   # residual variance free per dataset: weights 1 / residual variance of the dataset, iterated 3 times
    for (k in 1:3) { d[, w := 1 / var(resid(m)[.I]), by = dataset]; d[, w := w / mean(w)]; m <- lmer(f, data = d, weights = w, REML = TRUE, control = ctrl) }
  }
  s <- as.data.table(coef(summary(m)), keep.rownames = "term"); setnames(s, c("term", "beta", "se", "df", "t", "p"))
  s[, `:=`(axis = mod, spec = nm, n_models = uniqueN(d$model_id), n_units = uniqueN(d$dataset), singular = isSingular(m))]
  out[[length(out) + 1]] <- s
}
r <- rbindlist(out); fwrite(r, args[2])
options(width = 200); print(r[term != "(Intercept)", .(axis, spec, term, beta = round(beta, 4), se = round(se, 4), p = signif(p, 2), n_models, n_units, singular)])
