# Two-dataset control (user 2026-12-15): Tables 1-2 regressions on Natural Stories SPR (behavior) and Podcast ECoG (brain) alone.
#   pooled  : data/own_bench_seedmean.csv (seed means, one row per model) -> OLS  score_norm ~ memory*data + log_params
#   matched : reports/suite/report/own_report/own_fit_input.csv, same selection as reports/suite/wrapup/fit_wrapup.R
#             (rope reference, matched cells, no noisy); one row per network -> lmer with (1|arch) + (1|ms), zero-variance terms dropped
# Holm over the three constraint terms of each fit. Output: data/two_dataset_coef.csv
suppressPackageStartupMessages({ library(lme4); library(lmerTest); library(data.table) })
DS <- c(Behavior = "naturalstories_spr", Brain = "podcast_ieeg"); out <- list()
b <- fread("data/own_bench_seedmean.csv")
for (ax in names(DS)) {
  d <- b[dataset == DS[[ax]] & is.finite(score_norm)]
  m <- lm(score_norm ~ memory * data + log_params, data = d)
  s <- as.data.table(coef(summary(m)), keep.rownames = "term"); setnames(s, c("term", "beta", "se", "t", "p"))
  s[, `:=`(fit = "pooled", axis = ax, n = nrow(d), re = "")]; out[[length(out) + 1]] <- s
}
p <- fread("../reports/suite/report/own_report/own_fit_input.csv")[ptype != "noisy"]
p <- p[is.na(reference) | reference == "" | reference == "rope"][is.na(matched_rope) | as.logical(matched_rope)]
ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5), check.rankX = "silent.drop.cols")
for (ax in names(DS)) for (lv in c("fx_cls", "fx_type")) {
  x <- copy(p[dataset == DS[[ax]]])
  x[, `:=`(ms = paste(corpus, size, seed), Memory = as.integer(cat %in% c("Memory", "Memory + Data")), Data = as.integer(cat %in% c("Data", "Memory + Data")),
           ty = relevel(factor(sub(".*:", "", ctype)), ref = "vanilla"), co = relevel(factor(sub(":.*", "", ctype)), ref = "pile"))]
  rhs <- if (lv == "fx_cls") "Memory * Data" else "ty * co"
  keep <- c("arch", "ms")
  repeat {
    f <- as.formula(paste("score ~", rhs, "+ log_size +", paste(sprintf("(1 | %s)", keep), collapse = " + ")))
    m <- suppressMessages(lmer(f, data = x, REML = TRUE, control = ctrl))
    vc <- as.data.frame(VarCorr(m)); s2 <- vc$vcov[vc$grp == "Residual"]
    zero <- intersect(keep, vc$grp[vc$grp != "Residual" & vc$vcov <= 1e-6 * s2]); if (!length(zero)) break
    keep <- setdiff(keep, zero); if (!length(keep)) { m <- lm(as.formula(paste("score ~", rhs, "+ log_size")), data = x); break }
  }
  s <- as.data.table(coef(summary(m)), keep.rownames = "term")
  if (ncol(s) == 6) setnames(s, c("term", "beta", "se", "df", "t", "p")) else setnames(s, c("term", "beta", "se", "t", "p"))
  s[, term := sub("Memory", "memory", sub("Data", "data", sub("log_size", "log_params", term)))]
  s[, term := gsub("(^|:)co", "\\1data:", sub("^ty", "", term))]
  s[, `:=`(fit = if (lv == "fx_cls") "matched" else "matched_type", axis = ax, n = nrow(x), re = paste(keep, collapse = "+"))]; out[[length(out) + 1]] <- s
}
r <- rbindlist(out, fill = TRUE)[term != "(Intercept)"]
r[, p_holm := NA_real_]; r[term != "log_params", p_holm := p.adjust(p, "holm"), by = .(fit, axis)]
fwrite(r, "data/two_dataset_coef.csv"); print(r[, .(fit, axis, term, beta = round(beta, 4), se = round(se, 4), p = signif(p, 2), p_holm = signif(p_holm, 2), n, re)])
