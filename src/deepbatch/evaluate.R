args <- commandArgs(trailingOnly = TRUE)
method <- args[1]
set.seed(as.integer(args[4]))
x <- as.matrix(read.csv("x.csv", header = FALSE))
m <- read.csv("meta.csv")
factors <- strsplit(args[5], ",", fixed = TRUE)[[1]]
m[factors] <- lapply(m[factors], factor)
terms <- setdiff(names(m), "Block")
if (method %in% c("permanova", "permdisp")) {
    if (!requireNamespace("vegan", quietly = TRUE)) stop("Install R package vegan.")
    d <- dist(x)
    control <- permute::how(nperm = as.integer(args[2]), blocks = m$Block)
    if (method == "permanova") {
        formula <- reformulate(terms, response = "d")
        design <- model.matrix(reformulate(terms), m)
        if (qr(design)$rank < ncol(design) || nrow(m) <= ncol(design))
            stop("The batch design is aliased or lacks residual degrees of freedom.")
        result <- as.data.frame(vegan::adonis2(formula, m, permutations = control, by = "margin"))
    } else {
        if (any(table(m$Batch) < 2)) stop("PERMDISP requires replicated batches.")
        spread <- vegan::betadisper(d, m$Batch, type = "median", bias.adjust = TRUE)
        result <- as.data.frame(vegan::permutest(spread, permutations = control)$tab)
    }
} else if (method == "pvca") {
    if (!requireNamespace("pvca", quietly = TRUE)) stop("Install Bioconductor package pvca.")
    colnames(x) <- paste0("feature", seq_len(ncol(x)))
    rownames(x) <- rownames(m)
    eset <- Biobase::ExpressionSet(t(x), phenoData = Biobase::AnnotatedDataFrame(m))
    pv <- pvca::pvcaBatchAssess(eset, batch.factors = terms, threshold = as.numeric(args[3]))
    result <- data.frame(retained_share = as.numeric(pv$dat), row.names = pv$label)
} else {
    if (!requireNamespace("variancePartition", quietly = TRUE))
        stop("Install Bioconductor package variancePartition.")
    model <- reformulate(c(sprintf("(1|%s)", factors), setdiff(terms, factors)))
    colnames(x) <- paste0("feature", seq_len(ncol(x)))
    rownames(x) <- rownames(m)
    result <- as.data.frame(variancePartition::fitExtractVarPartModel(t(x), model, m))
}
write.csv(result, "result.csv")

