# Methods

Every method has its own page. *native* means that the package holds the code, *package* that it calls the named package, and a dash that the method does not run there.

## Find batch effects

| Method | Python | R | When |
|---|---|---|---|
| [Dense/sparse omnibus permutation test, with Euclidean PERMANOVA](adaptive.md) | native | native | most studies as the first test, because it finds both shifts spread over many features and strong shifts in a few. |
| [Adjusted variance shares](variance.md) | native | native | a quick answer to how much of the variation follows batch once the protected covariates are accounted for. |
| [Principal component regression](pcr.md) | native | native | data in which the main patterns matter most, because it measures how much of the leading principal components batch explains. |
| [Within-batch dispersion test](dispersion.md) | native | native | the question whether some batches are more spread out than others. |
| [Batch silhouette width](silhouette.md) | native | native | a quick score of how tightly samples of one batch sit together. |
| [Per-feature partial F tests](feature_f.md) | native | native | finding which features shift between batches once the protected covariates are accounted for. |
| [Per-feature Brown-Forsythe variance tests](feature_scale.md) | native | native | finding features whose spread differs between batches. |
| [Guided PCA](gpca.md) | native | native | testing for a batch effect that is not the largest source of variation, which ordinary PCA can miss. |
| [Per-feature Kruskal-Wallis tests](kruskal.md) | native | native | tests of single features when values are far from normal or hold outliers, because it uses ranks. |
| [Energy-distance test](energy.md) | native | native | finding any difference in distribution between batches, not only in the mean. |
| [ANOSIM](anosim.md) | native | native | reports in ecology and microbiome work, where its R value from 0 to 1 is well known. |
| [Maximum mean discrepancy](mmd.md) | native | native | finding differences of any shape between batches, such as extra clusters. |
| [Local inverse Simpson index](lisi.md) | native | native | larger sets such as single cells, to see how many batches meet around each cell. |
| [kBET-style neighbourhood rejection rate](knn_rejection.md) | native | native | larger sets such as single cells, to see how often the mix of batches around a cell departs from the overall mix. |
| [PVCA](pvca.md) | native | native | dividing the main variation between batch and other categorical factors. |
| [variancePartition](variancePartition.md) | R variancePartition | variancePartition | studies with several biological and technical factors, to see what share of each feature's variation each one explains. |
| [PERMDISP](permdisp.md) | R vegan | vegan | the question whether batches differ in spread, using the original vegan code. |
| [scIB metrics](scib.md) | scib-metrics | – | comparing integrated cell embeddings on how well batches mix and cell types stay apart. |
| [QC RSD and D-ratio](qc_metrics.md) | native | native | metabolomics and proteomics runs with repeated QC samples, to judge how precise each feature is. |
| [Missing values by batch](missing_by_batch.md) | native | native | proteomics and metabolomics tables before imputation, to see whether batches miss different features. |
| [Unusual samples within a batch](outlier_samples.md) | native | native | a first check for failed samples, which can distort any correction. |
| [Count-based batch test (edgeR)](count_batch_tests.md) | inmoose | edgeR | raw RNA-seq and ATAC-seq counts, to list the genes or peaks that differ between batches. |
| [Surrogate variables for unknown batches](sva_factors.md) | native | native | looking for strong patterns that the known batches do not explain, such as unrecorded batches. |
| [Run-order change points](change_points.md) | native | native | long runs with unknown or doubtful batch borders, because it uses the run order and not the batch labels. |
| [Batch-prediction classifier](classifier.md) | native | native | showing how recognisable batches are, because it predicts the batch of samples it has not seen. |
| [Intraclass correlation of replicates](icc.md) | native | native | studies with repeated measurements of the same samples, to see which features are reproducible. |
| [Reference-material signal-to-noise](snr.md) | native | native | studies with repeats of at least two different samples, to see whether real differences stand out from noise. |

## Remove batch effects

| Method | Python | R | When |
|---|---|---|---|
| [No correction](none.md) | native | native | data without a clear batch effect, and serves as the baseline for every comparison. |
| [Linear-model offsets (removeBatchEffect)](limma.md) | native | limma | batches that differ by a shift in level, including batches with a single sample. |
| [ComBat](combat.md) | native | sva | most bulk data with known batches, also small ones, because it uses all features together to align level and spread. |
| [Shrunken batch shifts and spread](shrink.md) | native | native | most bulk data, including tiny batches and batch effects in only a few features, and leaves data without a batch effect nearly unchanged. |
| [Ratio to shared reference](ratio.md) | native | native | studies with the same reference material in every batch, above all when batch and biology overlap completely. |
| [Per-batch mean centring](center_mean.md) | native | native | balanced studies in which every batch holds the same mix of groups. |
| [Per-batch median centring](center_median.md) | native | native | balanced studies with outliers, because the median reacts less to them than the mean. |
| [Per-batch mean and variance alignment](zscore.md) | native | native | balanced studies in which batches differ in both level and spread. |
| [Quantile normalisation](quantile.md) | native | native | samples that should share the same overall distribution of values. |
| [QC local-linear drift correction](qc_drift.md) | native | native | mass spectrometry runs with QC samples at four or more places in every batch, to remove drift within and between batches. |
| [Drift along the run order, without QC samples](drift.md) | native | – | runs with a known order but without QC samples, to remove slow patterns that many features share and that follow the run beyond chance. |
| [RUVg on a log scale](ruvg.md) | native | native | data with features that are known not to differ between groups. |
| [ComBat-seq](combat_seq.md) | inmoose | sva | raw RNA-seq counts when the next tool needs whole-number counts. |
| [Surrogate variable analysis](sva.md) | native | sva | studies with unrecorded sources of variation and a known biological group. |
| [RUV-III](ruv3.md) | native | native | studies in which the same samples were measured again in other batches, also when batch and biology overlap. |
| [RUVSeq (RUVg, RUVs)](ruvseq.md) | native | RUVSeq | RNA-seq counts with control genes, alone or together with replicate samples. |
| [Mean of internal standards](standard_mean.md) | native | native | targeted runs with a few internal standards that behave like the measured features. |
| [NOMIS](nomis.md) | native | native | metabolomics or lipidomics with several internal standards of different classes. |
| [CCMN](ccmn.md) | native | native | runs in which the measured metabolites interfere with the internal standards and the groups are known. |
| [B-MIS](bmis.md) | native | native | metabolomics with internal standards and pooled QC samples, when many features have no standard of their own. |
| [Harman](harman.md) | – | Harman | array data when keeping biology matters more than removing every trace of batch, because it keeps the risk of losing biology below a set limit. |
| [EigenMS](eigenms.md) | native | native | mass spectrometry data with unknown systematic trends and a known biological group. |
| [reComBat (regularised)](recombat.md) | native | native | large collections of public data whose many batches and covariates make ordinary ComBat impossible to fit. |
| [Longitudinal ComBat](longcombat.md) | native | native | studies that measured the same subjects several times, because it does not take the similarity of repeats for noise. |
| [QC-RFSC (statTarget)](qc_rfsc.md) | native | native | one long run with QC samples throughout. |
| [QC robust spline](qc_spline.md) | native | pmp | runs with at least five QC samples in every batch and smooth drift. |
| [TIGER](tiger.md) | – | TIGERr | metabolomics runs with at least five QC samples in every batch. |
| [batchCorr](batchcorr.md) | – | batchCorr | untargeted LC-MS data in which groups of features drift in different ways. |
| [proBatch](probatch.md) | – | proBatch | large proteomics studies whose signal drifts along the run, because it learns the drift from all samples and needs no QC samples. |
| [SERRF](serrf.md) | native | native | large untargeted metabolomics or lipidomics runs with at least eight QC samples in every batch. |
| [WaveICA](waveica.md) | native | native | metabolomics runs with a known run order, with or without QC samples. |
| [Harmony](harmony.md) | harmonypy | harmony | single cells as a fast first choice when batches share cell types. |
| [MNN / fastMNN](mnn.md) | – | batchelor | single cells when batches hold different mixes of cell types but share at least one. |
| [Seurat CCA / RPCA](seurat.md) | – | Seurat | single cells when batches share cell types but differ strongly, for example between technologies. |
| [LIGER](liger.md) | pyliger | rliger | single cells when both shared and batch-specific features matter, including scATAC data. |
| [BBKNN](bbknn.md) | bbknn | – | very large sets of single cells when a neighbour graph for clustering or UMAP is enough. |
| [Scanorama](scanorama.md) | scanorama | – | many batches of single cells that share only some of their cell types. |
| [scVI](scvi.md) | scvi-tools | – | large single-cell RNA data with complex batch effects. |
| [scANVI](scanvi.md) | scvi-tools | – | large or complex single-cell data in which many cells already have a trusted type. |
| [scGen](scgen.md) | – | – | single cells whose cell types are already labelled. |
| [scMerge](scmerge.md) | – | scMerge | single-cell RNA data with stably expressed genes and cell types shared between batches. |
| [Signac LSI integration](signac.md) | – | Signac | scATAC data with the same peaks in every batch. |
| [PRECAST](precast.md) | – | – | several spatial slides that share at least some cell types or tissue domains. |
| [BEclear](beclear.md) | – | BEclear | methylation beta values when only some genes in some batches are affected, because it leaves all other values alone. |
| [MMUPHin](mmuphin.md) | – | MMUPHin | microbiome counts from several studies or batches, because it allows for many zeros. |
| [PLSDA-batch](plsda_batch.md) | – | PLSDAbatch | microbiome data on the centred log-ratio scale with a known treatment, including uneven designs. |
| [ConQuR](conqur.md) | native | native | microbiome read counts when the corrected data must again be counts with many zeros. |
| [Percentile normalisation](percentile.md) | native | native | case-control microbiome studies with many controls in every batch, above all to pool several published studies. |
| [neuroHarmonize (nonlinear covariates)](neuroharmonize.md) | neuroHarmonize | – | imaging measures from several scanners when a covariate such as age has a curved effect. |
| [CytoNorm](cytonorm.md) | cytonormpy | – | cytometry studies with the same control sample in every batch. |
| [cyCombine](cycombine.md) | native | native | cytometry data without a shared control sample, also across technologies. |
