# Run from paperwriting with Rscript tacl_checks.R. No model fitting required.
b <- read.csv("data/own_bench_seedmean.csv")
b <- subset(b, dataset != "lpp_fmri" | !startsWith(model_id,"mistralai/Ministral-3"))
print(table(b$dataset))
x <- aggregate(score_norm ~ model_id + modality + n_params, b, median)
x <- reshape(x, direction="wide", idvar=c("model_id","n_params"),timevar="modality")
x <- subset(x,!startsWith(model_id,"mistralai/Ministral-3"))
stopifnot(nrow(x)==110, all(complete.cases(x)))
r <- function(y) residuals(lm(rank(y) ~ rank(x$n_params)))
print(with(x,cor(r(score_norm.behavioral),r(score_norm.neural))))
# Recompute the size pattern with one vote per reading corpus and neural dataset.
b$unit <- ifelse(b$modality=="behavioral",sub("_.*","",b$dataset),b$dataset)
b$percentile <- ave(b$score_norm,b$dataset,FUN=function(z) rank(z)/length(z))
u <- aggregate(percentile ~ model_id + modality + n_params + unit,b,mean)
print(table(u$unit))
v <- aggregate(percentile ~ model_id + modality + n_params,u,mean)
print(by(subset(v,modality=="behavioral" | model_id %in% x$model_id),~modality,
         function(z) cor(z$n_params,z$percentile,method="spearman")))
m <- read.csv("data/matched_input.csv")
stopifnot(nrow(m)==180*29, all(table(m$key,m$dataset)==1))
# Match before averaging. Balance penalty/window settings and seeds.
a <- aggregate(score ~ dataset + axis + corpus + size + seed + ptype,m,mean)
z <- merge(subset(a,ptype!="vanilla"),subset(a,ptype=="vanilla",select=-ptype),
           by=c("dataset","axis","corpus","size","seed"))
z$delta <- z$score.x-z$score.y
print(xtabs(delta~ptype+size+axis,aggregate(delta~ptype+size+axis,subset(z,corpus=="pile"),mean)))
print(aggregate(delta~ptype+corpus+axis,z,mean))
print(aggregate(delta~ptype+corpus+axis,subset(z,!dataset %in% c("pereira_fmri","broderick","megmasc")),mean))
# Pointwise t intervals for fitted coefficients, with saved Satterthwaite df.
d <- subset(read.csv("data/matched_coef.csv"),analysis=="main")
print(within(d, {lower <- beta-qt(.975,df)*se; upper <- beta+qt(.975,df)*se})[,c("term","level","axis","beta","lower","upper","p_holm")],digits=3)
# In-distribution predictive quality on the same reading texts, common tokenizer.
q <- subset(m,axis=="reading" & corpus=="pile")
print(table(q$ppl_set,useNA="always"))
stopifnot(all(is.finite(q$perplexity)),all(q$perplexity>0))
p <- aggregate(log(perplexity)~dataset+ptype+size+seed,q,mean)
names(p)[5] <- "lp"
p <- merge(p,subset(p,ptype=="vanilla",select=-ptype),by=c("dataset","size","seed"))
print(xtabs(ratio~ptype+size,transform(aggregate(I(lp.x-lp.y)~ptype+size,p,mean),ratio=exp(`I(lp.x - lp.y)`))))
# Count direction across evaluation sources, after averaging within corpus.
z$unit <- ifelse(z$axis=="reading",sub("_.*","",z$dataset),z$dataset)
h <- aggregate(delta~ptype+axis+unit,subset(z,corpus=="pile"),mean)
print(xtabs(positive~ptype+axis,transform(h,positive=as.integer(delta>0))))
print(subset(h,ptype=="noisy" & axis=="brain"))
# Recompute the size effect within each training family on complete cases.
w <- merge(x,unique(b[,c("model_id","lineage","family")]))
print(table(w$lineage))
wp <- subset(w,family!="attnc")
wc <- do.call(rbind,lapply(split(wp,wp$lineage),function(g) {
    if (length(unique(g$n_params))<3) return(NULL)
    c(reading=cor(g$n_params,g$score_norm.behavioral,method="spearman"),
      neural=cor(g$n_params,g$score_norm.neural,method="spearman"))
}))
print(wc)
print(colSums(wc*cbind(rep(-1,nrow(wc)),rep(1,nrow(wc)))>0))
# Observed scores, all settings contribute equally within each mechanism.
panel <- aggregate(score~size+ptype+axis,subset(a,corpus=="pile"),mean)
print(panel)
stopifnot(nrow(wc)==12,all(table(q$ppl_set)["common"]==nrow(q)))
