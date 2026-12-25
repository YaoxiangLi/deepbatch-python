# Methods that only the benchmark uses. Called by bulk_benchmark.py for one table at a time:
# Rscript competitors.R METHOD DIR TOOLS. DIR/x holds the values (features by samples), DIR/obs.csv batch and group.
# TOOLS holds Combat_ref.R and helper_seq.R of github.com/xiaoyu12/Combat-ref (MIT), commit f0c6d3f.
a <- commandArgs(TRUE)
obs <- read.csv(file.path(a[2], "obs.csv"), colClasses = "character")
path <- file.path(a[2], "x")
x <- matrix(readBin(path, "double", file.size(path) / 8), ncol = nrow(obs),
            dimnames = list(NULL, paste0("s", seq_len(nrow(obs)))))
rownames(x) <- paste0("f", seq_len(nrow(x)))
group <- if (length(unique(obs$group)) > 1) obs$group
y <- switch(a[1],
    combat_seq = sva::ComBat_seq(x, obs$batch, group),
    combat_ref = {
        suppressPackageStartupMessages(library(edgeR))
        for (f in c("helper_seq.R", "Combat_ref.R")) source(file.path(a[3], f), local = TRUE)
        ComBat_ref(x, obs$batch, group)
    },
    # The default of 100,000 repeats takes minutes for a large table.
    harman = Harman::reconstructData(Harman::harman(x, obs$group, obs$batch, limit = 0.95, numrepeats = 10000L,
                                                    printInfo = FALSE)),
    mmuphin = MMUPHin::adjust_batch(x, "batch", if (length(group)) "group",
                                    data = data.frame(obs, row.names = colnames(x)),
                                    control = list(verbose = FALSE, diagnostic_plot = NULL))$feature_abd_adj)
writeBin(as.vector(y), file.path(a[2], "y"))
