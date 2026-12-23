# The methods of the R package for cell_benchmark.py. Usage: Rscript cell_benchmark.R METHOD FOLDER DATASET
suppressMessages({library(Matrix); library(deepbatch)})
a <- commandArgs(TRUE)
folder <- file.path(a[2], a[3])
obs <- read.csv(file.path(folder, "obs.csv"), row.names = 1)
read <- function(what) {
    x <- as(readMM(file.path(folder, paste0(what, ".mtx"))), "CsparseMatrix")
    dimnames(x) <- list(read.csv(file.path(folder, paste0(what, "_features.csv")))[[1]], rownames(obs))
    x
}
raw <- a[1] %in% c("liger_r", "signac")
x <- read(if (raw) "counts" else "log")
if (!raw) x <- SummarizedExperiment::SummarizedExperiment(list(log = x), colData = obs)
set.seed(1)
seconds <- system.time(z <- switch(a[1],
    seurat_cca = integrateCells(x, method = "seurat", reduction = "cca"),
    seurat_rpca = integrateCells(x, method = "seurat"),
    mnn = integrateCells(x, method = "mnn"),
    signac = integrateCells(as.matrix(x), obs, "signac"),
    liger_r = integrateCells(as.matrix(x), obs, "liger")))[["elapsed"]]
dir.create(file.path(folder, "out"), showWarnings = FALSE)
write.table(signif(as.matrix(z), 6), gzfile(file.path(folder, "out", paste0(a[1], ".csv.gz"))), sep = ",",
    row.names = FALSE, col.names = FALSE)
cat(sprintf('{"seconds": %f}', seconds), file = file.path(folder, "out", paste0(a[1], ".json")))
cat(a[1], dim(z), round(seconds), "s\n")
