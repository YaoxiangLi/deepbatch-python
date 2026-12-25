# Recomputes the decision of bulk_decide.py from the raw results, with no shared code.
# Usage: Rscript bulk_check.R RESULTS.jsonl [CANDIDATE]
a <- c(commandArgs(TRUE), "shrink")
lines <- readLines(a[1])
get <- function(key, number = FALSE) {
    hit <- regmatches(lines, regexpr(paste0("\"", key, "\": (\"[^\"]*\"|[^,}]*)"), lines))
    out <- rep(NA_character_, length(lines))
    out[grepl(paste0("\"", key, "\": "), lines, fixed = TRUE)] <- sub("^\"[^\"]*\": ", "", hit)
    out[out %in% c("null", "NaN")] <- NA  # Without quotes; "null" in quotes is a kind of study.
    out <- gsub("\"", "", out)
    if (number) as.numeric(out) else out
}
text <- c("kind", "method", "dataset", "donor", "score", "effect", "seed")
d <- data.frame(sapply(text, get), sapply(c("rmse", "spread", "value", "false_positives", "power"), get, number = TRUE))
kinds <- c(gfrn = "rnaseq", tuberculosis = "rnaseq", quartet = "rnaseq", seqc = "rnaseq", crc = "microbiome",
           digestion = "microbiome", diabetes = "microbiome", bowel = "microbiome",
           mouse = "proteomics", ecoli = "proteomics",
           multipro_dia = "proteomics", multipro_dda = "proteomics", sister = "methylation", aging = "methylation",
           bladder = "microarray", olf = "microarray", ovarian = "microarray", atac = "atac")

# Mean log ratio of two methods over the same studies.
ratios <- function(x, column, one, other) {
    key <- paste(x$dataset, x$donor, x$score, x$seed)
    p <- x[x$method == one, ]; q <- x[x$method == other, ]
    at <- match(key[x$method == one], key[x$method == other])
    logs <- lapply(list(p[[column]], q[[column]][at]), function(v) log(pmax(v, 1e-12)))
    data.frame(p[c("dataset", "score", "effect")], r = logs[[1]] - logs[[2]])
}
per_set <- function(one, other) {
    real <- ratios(d[d$kind == "real" & d$score %in% c("effect", "replicate", "rsd"), ], "value", one, other)
    planted <- ratios(d[d$kind == "planted", ], "rmse", one, other)
    if (nrow(planted)) planted$score <- "planted"
    both <- rbind(real, planted)
    both <- both[!is.na(both$r), ]
    cells <- aggregate(r ~ dataset + score, both, mean)
    tapply(cells$r, cells$dataset, mean)
}
show <- function(v) {
    v <- v[!is.na(v)]
    half <- qt(0.975, length(v) - 1) * sd(v) / sqrt(length(v))
    round(exp(c(mean(v), mean(v) - half, mean(v) + half)), 3)
}
say <- function(...) cat(..., "\n")
sim <- d[d$kind == "simulated", ]
batchy <- sim[sim$effect != "null", ]
none <- sim[sim$effect == "null" & sim$method == a[2], ]
error <- function(m) exp(mean(ratios(batchy, "rmse", m, "none")$r))
null <- d[d$kind == "real" & d$score %in% "null" & d$method == a[2], ]
sets <- per_set(a[2], "combat")
type <- kinds[names(sets)]
type[is.na(type)] <- "metabolomics"
worst <- exp(tapply(sets, type, mean))
say(a[2], "against ComBat")
say(" 1. simulated", round(error(a[2]), 3), "ComBat", round(error("combat"), 3))
say(" 2. real", show(sets), "over", length(sets), "sets")
say(" 3. null", round(mean(none$rmse / none$spread), 3), "and", round(mean(tapply(null$value, null$dataset, mean)), 3))
say(" 4. worst type", names(which.max(worst)), round(max(worst), 3))
if (any(d$kind == "simulated test")) {
    s <- d[d$kind == "simulated test" & d$effect != "drift", ]
    r <- d[d$kind == "real test" & d$method == "test_groups", ]
    say("test_groups: false positives", round(mean(s$false_positives[s$method == "test_groups"]), 3), "and",
        round(mean(tapply(r$value, r$dataset, mean)), 3), "power",
        round(tapply(s$power, s$method, mean, na.rm = TRUE)[c("test_groups", "fixed_batches")], 3))
}
if ("drift" %in% d$method) {
    w <- ratios(batchy, "rmse", "drift", "shrink")
    say("drift: with", show(w$r[w$effect == "drift"]), "without", round(exp(mean(w$r[w$effect != "drift"])), 3),
        "real", round(exp(mean(per_set("drift", "shrink"))), 3))
}
