# Export the public datasets set aside for bulk_benchmark.py that come as R packages or from ExperimentHub.
# Usage: Rscript sealed_data.R OUT_DIR SIGNATURE_RDA CMD_METADATA_RDA
# Needs bladderbatch, HarmanData, curatedOvarianData, ExperimentHub, data/signature_data.rda of the BatchQC package and
# data/sampleMetadata.rda of curatedMetagenomicData.
a <- commandArgs(TRUE)
suppressMessages({library(Biobase); library(ExperimentHub)})
save_set <- function(name, x, obs) {
    x <- as.matrix(x)
    stopifnot(ncol(x) == nrow(obs), !anyNA(obs$batch))
    colnames(x) <- rownames(obs) <- paste0("s", seq_len(ncol(x)))
    if (nrow(x) > 20000) x <- x[seq(1, nrow(x), length.out = 20000), ]
    write.csv(signif(x, 7), gzfile(file.path(a[1], paste0(name, "_x.csv.gz"))))
    write.csv(obs, file.path(a[1], paste0(name, "_obs.csv")))
}
data(bladderdata, package = "bladderbatch")
p <- pData(bladderEset)
k <- p$cancer != "Biopsy" & p$batch %in% c(2, 5)  # The batches that hold both groups.
save_set("bladder", exprs(bladderEset)[, k], data.frame(batch = p$batch, group = p$cancer)[k, ])
data(OLF, package = "HarmanData")
save_set("olf", olf.data, data.frame(batch = olf.info$Batch, sample = paste0("t", olf.info$Treatment)))
sets <- lapply(paste0("GSE", c("2109", "20565", "26193", "30161", "9891"), "_eset"), function(n) {
    e <- new.env()
    data(list = n, package = "curatedOvarianData", envir = e)
    s <- e[[n]]
    s[, which(s$sample_type == "tumor" & s$histological_type == "ser" & s$summarygrade %in% c("low", "high"))]
})
genes <- Reduce(intersect, lapply(sets, rownames))
save_set("ovarian", do.call(cbind, lapply(sets, function(s) exprs(s)[genes, ])), data.frame(
    batch = rep(seq_along(sets), vapply(sets, ncol, 1L)), group = unlist(lapply(sets, function(s) s$summarygrade))))
load(a[2])
load(sub("signature_data", "batch_indicator", a[2]))
save_set("gfrn", signature_data, data.frame(batch = batch_indicator$batch,
                                            sample = paste0("c", batch_indicator$condition)))
hub <- ExperimentHub(ask = FALSE)
get_hub <- function(title) suppressMessages(hub[[tail(which(hub$title == title), 1)]])
sets <- lapply(paste0("GSE", c("107991", "107992", "107994", "101705", "84076")), function(g) {
    info <- as.data.frame(get_hub(paste0(g, "_column_data")))
    x <- as.matrix(get_hub(paste0(g, "_assay_reprocess_hg38")))
    both <- intersect(rownames(info)[info$TBStatus %in% c("PTB", "LTBI")], colnames(x))
    list(x = x[, both], group = info[both, "TBStatus"], batch = g)
})
genes <- Reduce(intersect, lapply(sets, function(s) rownames(s$x)))
save_set("tuberculosis", do.call(cbind, lapply(sets, function(s) s$x[match(genes, rownames(s$x)), ])), data.frame(
    batch = rep(vapply(sets, `[[`, "", "batch"), vapply(sets, function(s) ncol(s$x), 1L)),
    group = unlist(lapply(sets, `[[`, "group"))))
load(a[3])
m <- as.data.frame(sampleMetadata)
m <- m[m$body_site == "stool" & m$age_category %in% c("adult", "senior"), ]
gut <- function(name, disease, studies) {
    q <- m[m$study_name %in% studies & m$study_condition %in% c(disease, "control"), ]
    q <- q[!duplicated(paste(q$study_name, q$subject_id)), ]
    x <- lapply(studies, function(s) {
        titles <- grep(paste0("^2.*\\.", s, "\\.relative_abundance$"), hub$title, value = TRUE)
        y <- get_hub(sort(titles)[length(titles)])
        y <- y[grepl("s__[^|]*$", rownames(y)), intersect(q$sample_id, colnames(y))]
        reads <- q$number_reads[match(colnames(y), q$sample_id)]
        round(sweep(y, 2, reads / 100, `*`))  # Percentages back to counts.
    })
    species <- Reduce(union, lapply(x, rownames))
    full <- do.call(cbind, lapply(x, function(y) {
        z <- matrix(0, length(species), ncol(y), dimnames = list(species, colnames(y)))
        z[rownames(y), ] <- y
        z
    }))
    full <- full[rowMeans(full > 0) >= 0.2, ]
    q <- q[match(colnames(full), q$sample_id), ]
    save_set(name, full, data.frame(batch = q$study_name, group = q$study_condition))
}
gut("diabetes", "T2D", c("QinJ_2012", "KarlssonFH_2013", "SankaranarayananK_2015"))
gut("bowel", "IBD", c("HallAB_2017", "HMP_2019_ibdmdb", "LiJ_2014", "NielsenHB_2014"))
