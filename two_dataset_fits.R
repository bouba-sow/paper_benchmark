# Two-dataset control (user 2026-12-15): Tables 1-2 regressions on Natural Stories SPR (behavior) and Le Petit Prince fMRI (brain; Podcast ECoG until 2026-12-23) alone.
#   pooled  : data/own_bench_seedmean.csv (seed means, one row per model) -> OLS  score_norm ~ memory*data + log_params
# Holm over the three constraint terms of each fit. Output: data/two_dataset_coef.csv
suppressPackageStartupMessages({ library(lme4); library(lmerTest); library(data.table) })
DS <- c(Behavior = "naturalstories_spr", Brain = "lpp_fmri"); out <- list()
b <- fread("data/own_bench_seedmean.csv")
for (ax in names(DS)) {
  d <- b[dataset == DS[[ax]] & is.finite(score_norm)]
  m <- lm(score_norm ~ memory * data + log_params, data = d)
  s <- as.data.table(coef(summary(m)), keep.rownames = "term"); setnames(s, c("term", "beta", "se", "t", "p"))
  s[, `:=`(fit = "pooled", axis = ax, n = nrow(d), re = "")]; out[[length(out) + 1]] <- s
}
# matched cells: matched_fits.R (analysis "one"), five constraint types since 2026-12-18
r <- rbindlist(out, fill = TRUE)[term != "(Intercept)"]
r[, p_holm := NA_real_]; r[term != "log_params", p_holm := p.adjust(p, "holm"), by = .(fit, axis)]
fwrite(r, "data/two_dataset_coef.csv"); print(r[, .(fit, axis, term, beta = round(beta, 4), se = round(se, 4), p = signif(p, 2), p_holm = signif(p_holm, 2), n, re)])
