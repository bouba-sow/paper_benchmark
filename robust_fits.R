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
  noabove1  = list(sub = function(d) d[!dataset %in% c("pereira_fmri", "broderick", "megmasc")], re = "(1|dataset) + (1|model_id)"))
out <- list()
for (mod in c("Behavior", "Brain")) for (nm in names(spec)) {
  d <- spec[[nm]]$sub(d0[modality == mod & is.finite(score_norm)])
  m <- lmer(as.formula(paste("score_norm ~ memory * data + log_params +", spec[[nm]]$re)), data = d, REML = TRUE, control = ctrl)
  s <- as.data.table(coef(summary(m)), keep.rownames = "term"); setnames(s, c("term", "beta", "se", "df", "t", "p"))
  s[, `:=`(axis = mod, spec = nm, n_models = uniqueN(d$model_id), n_units = uniqueN(d$dataset), singular = isSingular(m))]
  out[[length(out) + 1]] <- s
}
r <- rbindlist(out); fwrite(r, args[2])
options(width = 200); print(r[term != "(Intercept)", .(axis, spec, term, beta = round(beta, 4), se = round(se, 4), p = signif(p, 2), n_models, n_units, singular)])
