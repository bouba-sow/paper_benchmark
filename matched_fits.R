# Matched regressions of the paper with five attention constraints (2026-12-18). Inputs from build_matched_inputs.py.
#   analysis  main (all datasets; axis reading | brain)   data/matched_input.csv
#             dlt, freq (word classes; easy-easy | any-hard, measures with >= 250 class words)   data/bins/<analysis>/own_fit_input.csv
#             md (percentile rank; lang | md)   data/md_rank_input.csv
#             one (Natural Stories SPR, Le Petit Prince fMRI alone)   data/matched_input.csv
#   level     fx_type     type * corpus + log10 size on the three soft constraints (ALiBi, forgetting, stick-breaking) and their standard
#                         twins (cells without a soft model are left out): the fit of the earlier version of the table.
#             fx_cls      the same networks, Memory * Data + log10 size (one indicator for the three soft constraints)
#             noisy       noisy-attention networks and their standard twins: Memory * Data + log10 size (Memory = noisy). The five
#                         lambda levels are levels of ONE type; each level is its own configuration (random intercept arch).
#             ngram       hard-window networks and their standard twins (Pile): Memory + log10 size; the three window sizes likewise.
#             noisy_size, ngram_size   the same with Memory x log10 size (centred): does the effect change with model size?
#             dose_noisy  noisy networks only: score ~ lambda step (0, 1e-4, 1e-3, 1e-2, 1e-1 coded 0..4, centred) + corpus + log10 size
#             dose_ngram  hard-window networks only: score ~ log2 receptive field (layers x (N - 1) + 1 tokens, centred) + log10 size
# Random intercepts as in reports/suite/wrapup/fit_wrapup.R (main, md: dataset, dataset x type, configuration, model, dataset x matched
# set; zero-variance terms dropped and the model refitted), bins/fit_bins.R (word classes: the same five, never dropped) and
# two_dataset_fits.R (one dataset: configuration, matched set; dropped at zero variance). Holm over the non-size terms of each fit.
# Run from paperwriting/: Rscript matched_fits.R   -> data/matched_coef.csv
suppressPackageStartupMessages({ library(lme4); library(lmerTest); library(data.table) })
ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5), check.rankX = "silent.drop.cols", check.conv.singular = "ignore")
SOFT <- c("alibi", "forgetting", "stickbreaking"); LAYERS <- c("27M" = 2, "46M" = 4, "125M" = 12)
prep <- function(x) {
  x <- copy(x)
  x[, `:=`(ty = relevel(factor(ptype), ref = "vanilla"), co = relevel(factor(corpus), ref = "pile"), cell = paste(corpus, size),
           Memory = as.integer(ptype != "vanilla"), Data = as.integer(corpus == "babylm"), dt = paste(dataset, ptype))]
  x[, lam := NA_real_]; x[ptype == "noisy", lam := match(as.numeric(sub("noisy_l", "", type)), c(0, 1e-4, 1e-3, 1e-2, 1e-1)) - 1]
  x[, rf := NA_real_]; x[ptype == "ngram", rf := log2(LAYERS[size] * (as.numeric(sub("window", "", type)) - 1) + 1)]
  stopifnot(!anyNA(x[ptype == "noisy", lam]), !anyNA(x[ptype == "ngram", rf]))
  x
}
fit1 <- function(x, rhs, re, prune, never = "dataset") {
  keep <- re
  repeat {
    if (!length(keep)) { m <- lm(as.formula(paste("y ~", rhs)), data = x); break }
    f <- as.formula(paste("y ~", rhs, "+", paste(sprintf("(1 | %s)", keep), collapse = " + ")))
    m <- suppressMessages(suppressWarnings(lmer(f, data = x, REML = TRUE, control = ctrl)))
    if (!prune) break
    vc <- as.data.frame(VarCorr(m)); s2 <- vc$vcov[vc$grp == "Residual"]
    zero <- setdiff(intersect(keep, vc$grp[vc$grp != "Residual" & vc$vcov <= 1e-6 * s2]), never)
    if (!length(zero)) break
    keep <- setdiff(keep, zero)
  }
  cf <- as.data.table(coef(summary(m)), keep.rownames = "term")
  if (ncol(cf) == 6) setnames(cf, c("term", "beta", "se", "df", "t", "p")) else { setnames(cf, c("term", "beta", "se", "t", "p")); cf[, df := df.residual(m)] }
  cf <- cf[term != "(Intercept)"]
  cf[, term := sub("^ty", "", term)]; cf[, term := gsub("(^|:)co", "\\1data:", term)]
  cf[, `:=`(re = paste(keep, collapse = "+"), n_models = uniqueN(x$key), n_measures = uniqueN(x$dataset), n_rows = nrow(x),
            singular = if (inherits(m, "lm")) FALSE else isSingular(m))]
  cf
}
levels_of <- function(x, re, prune, never = "dataset") {
  o <- list()
  # the three soft constraints and their standard twins (cells that contain a soft model): by type, and with one indicator
  s <- x[ptype %in% c("vanilla", SOFT)]; s <- s[cell %in% unique(s[ptype %in% SOFT, cell])]; s[, ty := droplevels(ty)]
  o$fx_type <- fit1(s, "ty * co + log_size", re, prune, never)
  o$fx_cls <- fit1(s, "Memory * Data + log_size", re, prune, never)
  # noisy attention and the hard window, each against the standard twins of its cells (Memory = the mechanism). A separate fit per
  # mechanism: in one fit with five types, the variance of the noisy effect across datasets and its different relation with size
  # entered the shared variance components and the common size slope, and the standard errors of every type tripled.
  n <- x[ptype %in% c("vanilla", "noisy")]; n[, ls_c := log_size - mean(unique(log_size))]
  o$noisy <- fit1(n, "Memory * Data + log_size", re, prune, never)
  o$noisy_size <- fit1(n, "Memory * Data + Memory * ls_c", re, prune, never)
  g <- x[ptype %in% c("vanilla", "ngram") & corpus == "pile"]; g[, ls_c := log_size - mean(unique(log_size))]
  o$ngram <- fit1(g, "Memory + log_size", re, prune, never)
  o$ngram_size <- fit1(g, "Memory * ls_c", re, prune, never)
  # dose within mechanism (dataset x type is constant within one mechanism: left out)
  rd <- setdiff(re, "dt")
  n <- x[ptype == "noisy"]; n[, lam_c := lam - mean(lam)]
  o$dose_noisy <- fit1(n, "lam_c + co + log_size", rd, prune, never)
  g <- x[ptype == "ngram"]; g[, rf_c := rf - mean(rf)]
  o$dose_ngram <- fit1(g, "rf_c + log_size", rd, prune, never)
  rbindlist(lapply(names(o), function(k) o[[k]][, level := k]), fill = TRUE)
}
out <- list(); add <- function(r, an, ax) { r[, `:=`(analysis = an, axis = ax)]; out[[length(out) + 1]] <<- r }
RE5 <- c("dataset", "dt", "arch", "key", "ms")
m <- prep(fread("data/matched_input.csv")); m[, `:=`(y = score, ms = paste(dataset, corpus, size, seed))]
for (ax in c("reading", "brain")) add(levels_of(m[axis == ax], RE5, TRUE), "main", ax)
for (an in c("dlt", "freq")) {
  b <- prep(fread(sprintf("data/bins/%s/own_fit_input.csv", an))[n_class >= 250 & is.finite(score)]); b[, `:=`(y = score, ms = paste(dataset, corpus, size, seed))]
  for (ax in c("easy-easy", "any-hard")) add(levels_of(b[axis == ax], RE5, FALSE), an, ax)
}
d <- prep(fread("data/md_rank_input.csv")); d[, `:=`(y = score, ms = paste(dataset, corpus, size, seed))]
for (ax in c("lang", "md")) add(levels_of(d[axis == ax], RE5, TRUE), "md", ax)
for (ds in c("naturalstories_spr", "lpp_fmri")) {
  x <- m[dataset == ds]; x[, ms := paste(corpus, size, seed)]
  add(levels_of(x, c("arch", "ms"), TRUE, never = character()), "one", ds)
}
r <- rbindlist(out, fill = TRUE)
r[, p_holm := NA_real_]; r[!grepl("log_size|ls_c$", term) | grepl(":", term) & grepl("ls_c", term), p_holm := p.adjust(p, "holm"), by = .(analysis, axis, level)]
r[, `:=`(lo = beta - 1.96 * se, hi = beta + 1.96 * se)]
fwrite(r, "data/matched_coef.csv"); options(width = 230)
print(r[, .(analysis, axis, level, term, beta = round(beta, 4), se = round(se, 4), lo = round(lo, 3), hi = round(hi, 3), p = signif(p, 2), ph = signif(p_holm, 2), n_models, n_measures, re, singular)], nrows = 500)
