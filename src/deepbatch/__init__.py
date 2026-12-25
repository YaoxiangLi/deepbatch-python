"""Batch assessment on labeled, analysis-scale molecular measurements."""
from .model import BatchFit, fit_batch, reference_correct, reference_dispersion
from .assays import detection_rates, log_cpm, methylation_log_odds, peak_jaccard
from .evaluation import (adaptive_location_test, feature_batch_tests, guided_pca, pc_batch_share, qc_metrics,
                         reference_contrast, silhouette)
from .upstream import r_evaluation, single_cell_evaluation

__all__ = ["BatchFit", "fit_batch", "reference_correct", "detection_rates",
           "log_cpm", "methylation_log_odds", "peak_jaccard", "reference_dispersion",
           "guided_pca", "pc_batch_share", "qc_metrics", "reference_contrast",
           "r_evaluation", "single_cell_evaluation", "feature_batch_tests", "silhouette",
           "adaptive_location_test"]

from .datasets import Dataset, catalog, load_dataset
from .evaluation import evaluate
from .correction import fit_correction
from .simulation import SimulationConfig, Simulation, simulate
from .benchmark import benchmark_evaluation, benchmark_correction

__all__ += ["Dataset", "catalog", "load_dataset", "evaluate", "fit_correction",
            "SimulationConfig", "Simulation", "simulate", "benchmark_evaluation", "benchmark_correction"]


from .design import DesignCheck, check_design, cramers_v
from .detection import (Detection, batch_classifier, change_points, hidden_factors, replicate_icc,
                        signal_to_noise, detect, dispersion_test, energy_test, feature_rank_tests, feature_scale_tests,
                        knn_batch_rejection, lisi, pca_scores, permutation_tests)
from .methods import CorrectionResult, correct
from ._shrinkage import shrunken_offsets
from .compare import compare_methods, rank_scores
from .registry import cite_methods, list_methods
from .suggest import suggest_methods
from .report import report

__all__ += ["DesignCheck", "check_design", "cramers_v", "Detection", "detect", "dispersion_test", "energy_test",
            "batch_balanced_neighbors", "batch_classifier", "change_points", "hidden_factors", "replicate_icc", "signal_to_noise",
            "feature_rank_tests", "feature_scale_tests", "knn_batch_rejection", "lisi", "pca_scores",
            "permutation_tests", "CorrectionResult", "correct", "shrunken_offsets", "compare_methods", "rank_scores",
            "list_methods", "cite_methods", "suggest_methods", "report"]

from .readers import (Study, from_anndata, from_mudata, merge_peaks, read_10x_h5, read_10x_mtx, read_biom, read_diann,
                      read_fcs, read_featurecounts, read_fragpipe, read_htseq, read_maxquant, read_msdial, read_mzmine,
                      read_progenesis, read_proteome_discoverer, read_salmon, read_skyline, read_spectronaut, read_star,
                      read_table, read_xcms)
from .presets import PRESETS, Prepared, prepare
from .integration import batch_balanced_neighbors, correct_counts, integrate

__all__ += ["Study", "from_anndata", "from_mudata", "merge_peaks", "read_10x_h5", "read_10x_mtx", "read_biom",
            "read_diann", "read_fcs", "read_featurecounts", "read_fragpipe", "read_htseq", "read_maxquant", "read_msdial",
            "read_mzmine", "read_progenesis", "read_proteome_discoverer", "read_salmon", "read_skyline",
            "read_spectronaut", "read_star", "read_table", "read_xcms", "PRESETS", "Prepared", "prepare",
            "correct_counts", "integrate"]

from ._detection_more import (MissingTest, anosim_test, count_batch_tests, missing_by_batch, mmd_test, outlier_samples,
                              pvca)

__all__ += ["MissingTest", "anosim_test", "count_batch_tests", "missing_by_batch", "mmd_test", "outlier_samples", "pvca"]

from .planning import design_efficiency, group_power, plan_batches

__all__ += ["design_efficiency", "group_power", "plan_batches"]

from ._testing import test_groups

__all__ += ["test_groups"]
