# Export the public datasets that were set aside for the deciding benchmark run.
# Usage: Rscript heldout_data.R SEQC_DATA_DIR OUT_DIR
# Needs pmp (MTBLS79), TIGERr (KORA FF4 QC samples), batchCorr (ThreeBatchData), proBatch
# (multi-laboratory E. coli) and the ILM_refseq_gene files of the seqc package.
a <- commandArgs(TRUE)
save_set <- function(name, x, obs) {
    stopifnot(ncol(x) == nrow(obs))
    colnames(x) <- rownames(obs) <- paste0("s", seq_len(ncol(x)))
    write.csv(x, gzfile(file.path(a[2], paste0(name, "_x.csv.gz"))))
    write.csv(obs, file.path(a[2], paste0(name, "_obs.csv")))
}
data(MTBLS79, package = "pmp")
m <- as.data.frame(SummarizedExperiment::colData(MTBLS79))
save_set("mtbls79", SummarizedExperiment::assay(MTBLS79), data.frame(batch = paste0("b", m$Batch),
    group = m$Class, sample = m$Class2, reference = m$Class == "QC"))
data(FF4_qc, package = "TIGERr")
save_set("ff4", t(as.matrix(FF4_qc[, -(1:5)])), data.frame(batch = FF4_qc$plateID, sample = FF4_qc$sampleType,
    reference = FF4_qc$sampleType == "QC",
    order = 1000 * as.integer(factor(FF4_qc$plateID)) + FF4_qc$injectionOrder))
data(ThreeBatchData, package = "batchCorr")
save_set("threebatch", t(PTfill), data.frame(batch = meta$batch, sample = meta$grp, reference = meta$grp == "QC",
    order = 1000 * as.integer(meta$batch) + meta$inj))
data(example_ecoli_data, package = "proBatch")
m <- example_ecoli_data$all_metadata
save_set("ecoli", as.matrix(example_ecoli_data$all_protein_groups[, m$Run]), data.frame(batch = m$Lab, group = m$Condition))
# SEQC: lanes and flow cells are summed; library 5 was prepared once for all sites and is left out.
sets <- lapply(Sys.glob(file.path(a[1], "ILM_refseq_gene_*.rda")), function(f) {
    e <- new.env()
    d <- get(load(f, e), e)
    x <- as.matrix(d[!d$IsERCC, -(1:4)])
    k <- sub("_L.*", "", colnames(x))
    x <- t(rowsum(t(x), k))
    rownames(x) <- d$EntrezID[!d$IsERCC]
    x[, grepl("^[A-D]_[1-4]$", colnames(x))]
})
site <- sub(".*_(.*)\\.rda", "\\1", Sys.glob(file.path(a[1], "ILM_refseq_gene_*.rda")))
genes <- Reduce(intersect, lapply(sets, rownames))
save_set("seqc", do.call(cbind, lapply(sets, function(x) x[genes, ])), data.frame(
    batch = rep(site, vapply(sets, ncol, 1L)), group = substr(unlist(lapply(sets, colnames)), 1, 1)))
