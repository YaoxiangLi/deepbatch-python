"""The readers on small invented files that follow the layout of each tool (tests/data/readers)."""
import gzip
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

import deepbatch as db

EX = Path(__file__).parent / "data/readers"
NA = np.nan


def has(name):
    return importlib.util.find_spec(name) is not None


class ReaderCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, name, text):
        path = self.folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def check(self, s, samples, features, values, data_type):
        self.assertEqual(list(s.matrix.index), samples)
        self.assertEqual(list(s.matrix.columns), features)
        np.testing.assert_allclose(s.matrix, values)
        self.assertEqual(s.data_type, data_type)
        self.assertTrue(s.obs.index.equals(s.matrix.index))
        self.assertTrue(s.features.index.equals(s.matrix.columns))


class TableTests(ReaderCase):
    def test_separator_decimal_comma_and_compression(self):
        want = [[1.5, NA], [2, 4]]
        for text in ("id,a,b\ng1,1.5,2\ng2,,4\n", "id\ta\tb\ng1\t1.5\t2\ng2\tNA\t4\n", "id;a;b\ng1;1,5;2\ng2;NaN;4\n",
                     '\ufeff"id";"a";"b"\n"g1";"1,5";"2"\n"g2";"";"4"\n', '"a","b"\n"g1",1.5,2\n"g2",NA,4\n'):
            path = self.write("x.txt", text)
            self.check(db.read_table(path), ["a", "b"], ["g1", "g2"], want, None)
            zipped = self.folder / "x.txt.gz"
            zipped.write_bytes(gzip.compress(path.read_bytes()))
            self.check(db.read_table(zipped), ["a", "b"], ["g1", "g2"], want, None)

    def test_samples_in_rows_and_metadata(self):
        path = self.write("x.csv", "note,sample,g1,g1\n1,b,1,2\n2,a,3,4\n")
        meta = self.write("m.tsv", "sample\tbatch\na\t1\nb\t2\nc\t3\n")
        s = db.read_table(path, meta, samples="rows", id_column="sample", data_type="proteomics")
        self.check(s, ["b", "a"], ["note", "g1", "g1.1"], [[1, 1, 2], [2, 3, 4]], "proteomics")
        self.assertEqual(s.obs.batch.tolist(), [2, 1])
        with self.assertRaisesRegex(ValueError, "No column 'name'. This file has: note, sample, g1"):
            db.read_table(path, id_column="name")

    def test_text_in_sample_columns_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Non-numeric values in: gene, b, for example 'G1'"):
            db.read_table(self.write("x.csv", "id,gene,a,b\n1,G1,1,2\n2,G2,3,<5\n"))

    def test_commas_between_thousands_are_not_decimal_commas(self):
        with self.assertRaisesRegex(ValueError, "Non-numeric values in: b, for example '1,234'"):
            db.read_table(self.write("x.txt", "id\ta\tb\ng1\t5\t1,234\ng2\t7\t999\n"))
        s = db.read_table(self.write("x.txt", "id\ta\tb\ng1\t5\t1,234\ng2\t1,5E+07\t0,999\n"))
        self.check(s, ["a", "b"], ["g1", "g2"], [[5, 1.5e7], [1.234, 0.999]], None)

    @unittest.skipUnless(has("openpyxl"), "openpyxl not installed")
    def test_excel_sheets(self):
        for sheet in (1, "Data"):
            s = db.read_table(EX / "table.xlsx", sheet=sheet)
            self.check(s, ["S1", "S2"], ["F1", "F2"], [[1.5, NA], [2, 4]], None)

    def test_old_excel_files_are_refused(self):
        (self.folder / "x.xls").write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
        with self.assertRaisesRegex(ValueError, "old Excel format"):
            db.read_table(self.folder / "x.xls")

    def test_wrong_files_name_the_columns_looked_for(self):
        path = self.write("x.csv", "some,table\na,b\n")
        for read, words in ((db.read_maxquant, "Majority protein IDs"), (db.read_diann, "Protein.Group"),
                            (db.read_fragpipe, "Protein ID"), (db.read_spectronaut, "PG.ProteinGroups"),
                            (db.read_proteome_discoverer, "Accession"), (db.read_skyline, "Replicate Name"),
                            (db.read_msdial, "Class"), (db.read_mzmine, "row ID"), (db.read_xcms, "mzmed"),
                            (db.read_progenesis, "Compound"), (db.read_featurecounts, "Geneid"),
                            (db.read_star, "N_unmapped"), (db.read_salmon, "NumReads"), (db.read_biom, "#OTU ID"),
                            (db.read_htseq, "gene names")):
            with self.assertRaisesRegex(ValueError, words):
                read(path)


class ProteomicsTests(ReaderCase):
    def test_fragpipe(self):
        s = db.read_fragpipe(EX / "fragpipe.tsv")
        self.check(s, ["A_1", "B_1"], ["P00001", "P00002"], [[1100.5, 3100], [2100, NA]], "proteomics")
        self.assertEqual(s.features.Gene.tolist(), ["ONE", "TWO"])
        self.assertEqual(s.features.Description.iloc[1], '5"-nucleotidase')
        counts = db.read_fragpipe(EX / "fragpipe.tsv", quantity="Spectral Count")
        self.check(counts, ["A_1", "B_1"], ["P00001", "P00002"], [[4, 3], [5, 0]], "proteomics")  # Zero is a count.
        with self.assertRaisesRegex(ValueError, "This file has: Spectral Count, Intensity, MaxLFQ Intensity"):
            db.read_fragpipe(EX / "fragpipe.tsv", quantity="Unique Intensity")

    def test_spectronaut(self):
        s = db.read_spectronaut(EX / "spectronaut.tsv")
        self.check(s, ["A_1", "B_1"], ["P00001", "P00002;P00009", "P00003"], [[1000.5, NA, 300], [2000.25, NA, 400]],
                   "proteomics")
        n = db.read_spectronaut(EX / "spectronaut.tsv",
                                quantity="PG.NrOfStrippedSequencesIdentified (Experiment-wide)")
        self.assertEqual(n.matrix.loc["A_1"].tolist(), [4, 2, 1])
        long = self.write("long.tsv", "R.FileName\tPG.ProteinGroups\tPG.Quantity\nA_1\tP1\t5\n")
        with self.assertRaisesRegex(ValueError, r"They look like '\[1\] A1.raw.PG.Quantity'"):
            db.read_spectronaut(long)

    def test_proteome_discoverer(self):
        s = db.read_proteome_discoverer(EX / "proteome_discoverer.txt")
        # The contaminant and the two proteins that are not master proteins are gone.
        self.check(s, ["F1_126", "F1_127N", "F2_126"], ["P00001", "P00002"], [[100.5, 300], [200, NA], [50, 70]],
                   "proteomics")
        self.assertEqual(s.obs.loc["F2_126"].to_dict(), {"file": "F2", "channel": "126", "type": "Control",
                                                         "condition": "A"})

    @unittest.skipUnless(has("openpyxl"), "openpyxl not installed")
    def test_proteome_discoverer_excel(self):
        s = db.read_proteome_discoverer(EX / "proteome_discoverer.xlsx", quantity="Abundances (Normalized)")
        self.check(s, ["F1_126", "F1_127N", "F2_126"], ["P00001", "P00002"], [[110.5, 310], [190, NA], [60, 80]],
                   "proteomics")

    def test_skyline(self):
        s = db.read_skyline(EX / "skyline.csv")
        # Transitions are added up, charge states stay apart, decoys are gone, and the area of zero is missing.
        self.check(s, ["A_1", "B_1"], ["PEPC[+57]TIDEK_2", "PEPC[+57]TIDEK_3", "LGGNEQVTR_2"],
                   [[150.5, 30, 70], [200, NA, NA]], "proteomics")
        self.assertEqual(s.obs.Condition.tolist(), ["A", "B"])
        self.assertEqual(s.features["Protein Name"].tolist(), ["sp|P00001|ONE"] * 2 + ["iRT"])
        with self.assertRaisesRegex(ValueError, "Columns looked for: Total Area"):
            db.read_skyline(EX / "skyline.csv", quantity="Total Area")

    def test_skyline_molecules(self):
        s = db.read_skyline(EX / "skyline_molecules.csv")
        # The total area is repeated for each transition and must count once.
        self.check(s, ["QC_1", "S_1"], ["Alanine_[M+H]+", "Serine_[M+H]+"], [[1000.5, 300], [900, NA]], "metabolomics")
        self.assertEqual(s.obs["Sample Type"].tolist(), ["Quality Control", "Unknown"])

    def test_msstats_keeps_labels_apart(self):
        s = db.read_skyline(EX / "msstats.csv")
        self.check(s, ["A_1", "B_1"], ["PEPTIDEK_2_L", "PEPTIDEK_2_H"], [[100, 1000], [NA, 1100]], "proteomics")
        self.assertEqual(s.obs.columns.tolist(), ["Condition", "BioReplicate", "Run"])


class MetabolomicsTests(ReaderCase):
    def test_mzmine(self):
        s = db.read_mzmine(EX / "mzmine.csv")
        self.check(s, ["A_1", "B_1"], ["1", "2"], [[5000.5, NA], [6000, 3500]], "metabolomics")
        self.assertEqual(s.features["row m/z"].tolist(), [120.0655, 166.0863])
        area = db.read_mzmine(EX / "mzmine_modular.csv")
        self.assertTrue(area.matrix.equals(s.matrix))
        height = db.read_mzmine(EX / "mzmine_modular.csv", quantity="height")
        self.check(height, ["A_1", "B_1"], ["1", "2"], [[1000, NA], [2000, 700]], "metabolomics")

    def test_xcms(self):
        s = db.read_xcms(EX / "xcms.csv")
        # The columns A and B count the peaks of each sample class.
        self.check(s, ["S1", "S2", "S3"], ["FT1", "FT2"], [[5000.5, 3500], [5100, NA], [6000, 3700]], "metabolomics")
        self.assertIn("A", s.features)
        two = db.read_xcms(EX / "xcms.csv", samples=["S1", "S3"])
        self.assertEqual(list(two.matrix.index), ["S1", "S3"])
        with self.assertRaisesRegex(ValueError, "No column 'S9'"):
            db.read_xcms(EX / "xcms.csv", samples=["S9"])
        plain = db.read_xcms(self.write("x.csv", "mz,rt,A_1.mzML,B_1.mzML\n120.0655,75.1,1,2\n166.0863,210.4,3,4\n"))
        self.check(plain, ["A_1", "B_1"], ["M120T75", "M166T210"], [[1, 3], [2, 4]], "metabolomics")

    def test_progenesis(self):
        names = ["1.25_120.0655m/z", "3.50_165.0790n"]
        s = db.read_progenesis(EX / "progenesis.csv")
        self.check(s, ["A_1", "A_2", "B_1"], names, [[5000.5, NA], [5100, 3400], [6000, 3500]], "metabolomics")
        self.assertEqual(s.obs["class"].tolist(), ["A", "A", "B"])
        self.assertEqual(s.features["m/z"].tolist(), [120.0655, 166.0863])
        raw = db.read_progenesis(EX / "progenesis.csv", quantity="Raw abundance")
        self.check(raw, ["A_1", "A_2", "B_1"], names, [[4000.5, NA], [4100, 2400], [5000, 2500]], "metabolomics")
        # A file with raw abundances only.
        rows = [r.split(",") for r in (EX / "progenesis.csv").read_text().splitlines()]
        path = self.write("raw.csv", "\n".join(",".join(r[:5] + r[8:]) for r in rows))
        one = db.read_progenesis(path, quantity="Raw abundance")
        self.assertTrue(one.matrix.equals(raw.matrix))
        with self.assertRaisesRegex(ValueError, "This file has: Raw abundance"):
            db.read_progenesis(path)


class CountTests(ReaderCase):
    def test_star(self):
        s = db.read_star(EX / "star")
        self.check(s, ["A_1", "B_1"], ["G1", "G2", "G3"], [[100, 0, 50], [200, 0, 100]], "rnaseq")
        self.assertEqual(s.obs.N_noFeature.tolist(), [3, 6])
        s = db.read_star(EX / "star", strand="reverse")
        self.check(s, ["A_1", "B_1"], ["G1", "G2", "G3"], [[98, 0, 49], [196, 0, 98]], "rnaseq")
        with self.assertWarnsRegex(UserWarning, "strand='reverse'"):
            db.read_star(EX / "star", strand="forward")
        with self.assertRaisesRegex(ValueError, "'unstranded', 'forward' or 'reverse'"):
            db.read_star(EX / "star", strand="yes")

    def test_sample_names_come_from_files_lists_or_dicts(self):
        files = [EX / "star/B_1_ReadsPerGene.out.tab", EX / "star/A_1_ReadsPerGene.out.tab"]
        self.assertEqual(list(db.read_star(files).matrix.index), ["B_1", "A_1"])
        self.assertEqual(list(db.read_star({"x": files[1]}).matrix.index), ["x"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            db.read_star([files[0], files[0]])
        with self.assertRaisesRegex(ValueError, "No files"):
            db.read_star(self.folder)

    def test_files_are_joined_by_gene(self):
        text = (EX / "star/A_1_ReadsPerGene.out.tab").read_text()
        self.write("a_ReadsPerGene.out.tab", text)
        self.write("b_ReadsPerGene.out.tab", "\n".join(reversed(text.splitlines())))
        self.check(db.read_star(self.folder), ["a", "b"], ["G1", "G2", "G3"], [[100, 0, 50]] * 2, "rnaseq")
        self.write("b_ReadsPerGene.out.tab", text.replace("G3", "G4"))
        with self.assertRaisesRegex(ValueError, "a and b list different features"):
            db.read_star(self.folder)

    def test_htseq(self):
        s = db.read_htseq(EX / "htseq")
        self.check(s, ["A_1", "B_1"], ["G1", "G2", "G3"], [[98, 0, 49], [196, 0, 98]], "rnaseq")
        self.assertEqual(s.obs.no_feature.tolist(), [4, 8])
        # One table with a header, gene names and several samples.
        path = self.write("all.tsv", "\tname\tA_1.bam\tB_1.bam\nG1\tONE\t5\t6\nG2\t\t0\t1\n__no_feature\t\t2\t3\n")
        self.check(db.read_htseq(path), ["A_1", "B_1"], ["G1", "G2"], [[5, 0], [6, 1]], "rnaseq")

    def test_salmon(self):
        s = db.read_salmon(EX / "salmon")
        self.check(s, ["A_1", "B_1"], ["T1.1", "T2.3", "T3.1"], [[60, 40, 0], [120, 79, 0]], "rnaseq")
        # Sums are taken before rounding: 120.5 + 79 is 199.5. Versions such as .1 may be missing in tx2gene.
        genes = db.read_salmon(EX / "salmon", EX / "salmon/tx2gene.csv")
        self.check(genes, ["A_1", "B_1"], ["G1", "G2"], [[100, 0], [200, 0]], "rnaseq")
        pairs = pd.DataFrame({"tx": ["T1.1", "T2.3"], "gene": ["G1", "G2"]})
        with self.assertWarnsRegex(UserWarning, "1 of 3 transcripts are not in tx2gene"):
            part = db.read_salmon(EX / "salmon", pairs)
        self.check(part, ["A_1", "B_1"], ["G1", "G2"], [[60, 40], [120, 79]], "rnaseq")
        with self.assertRaisesRegex(ValueError, "No transcript is in tx2gene"):
            db.read_salmon(EX / "salmon", pairs.assign(tx="X"))

    def test_featurecounts(self):
        s = db.read_featurecounts(EX / "featurecounts.txt")
        self.check(s, ["A_1", "B_1"], ["G1", "G2"], [[98, 0], [196, 0]], None)
        self.assertEqual(s.features.gene_name.tolist(), ["ONE", "TWO"])


class SingleCellTests(ReaderCase):
    cells, genes, peak = ["AAAC-1", "AAAG-1"], ["ENSG01", "ENSG02"], ["chr1:100-200"]

    def test_10x_folder(self):
        s = db.read_10x_mtx(EX / "tenx_multiome")
        self.check(s, self.cells, self.genes + self.peak, [[5, 0, 2], [0, 7, 0]], None)
        s = db.read_10x_mtx(EX / "tenx_multiome", feature_type="Gene Expression")
        self.check(s, self.cells, self.genes, [[5, 0], [0, 7]], "scrna")
        with self.assertRaisesRegex(ValueError, "This file has: Gene Expression, Peaks"):
            db.read_10x_mtx(EX / "tenx_multiome", feature_type="Antibody Capture")
        s = db.read_10x_mtx(EX / "tenx_atac")
        self.check(s, self.cells, ["chr1:100-200", "chr2:30-90"], [[4, 0], [0, 6]], "scatac")

    def test_10x_folder_with_sample_names_and_gzip(self):
        for name in ("matrix.mtx", "barcodes.tsv"):
            text = (EX / "tenx_multiome" / name).read_bytes()
            (self.folder / f"GSM1_{name}.gz").write_bytes(gzip.compress(text))
        self.write("GSM1_genes.tsv", "ENSG01\tONE\nENSG02\tTWO\nENSG03\tTHREE\n")  # The layout before Cell Ranger 3.
        s = db.read_10x_mtx(self.folder, prefix="GSM1_")
        self.check(s, self.cells, self.genes + ["ENSG03"], [[5, 0, 2], [0, 7, 0]], "scrna")
        with self.assertRaisesRegex(ValueError, "prefix"):
            db.read_10x_mtx(self.folder)
        self.write("GSM1_genes.tsv", "ENSG01\tONE\n")
        with self.assertRaisesRegex(ValueError, "3 rows and 2 columns, but the folder lists 1 features and 2 cells"):
            db.read_10x_mtx(self.folder, prefix="GSM1_")

    @unittest.skipUnless(has("h5py"), "h5py not installed")
    def test_10x_h5(self):
        s = db.read_10x_h5(EX / "tenx.h5")
        self.assertTrue(s.matrix.eq(db.read_10x_mtx(EX / "tenx_multiome").matrix).all(axis=None))
        s = db.read_10x_h5(EX / "tenx.h5", feature_type="Peaks")
        self.check(s, self.cells, self.peak, [[2], [0]], "scatac")
        with self.assertRaisesRegex(ValueError, "Choose the genome to read: GRCh38"):
            db.read_10x_h5(EX / "tenx.h5", genome="mm10")

    @unittest.skipUnless(has("h5py"), "h5py not installed")
    def test_10x_h5_before_cell_ranger_3(self):
        import h5py
        path = self.folder / "old.h5"
        with h5py.File(path, "w") as f:
            for genome, value in (("hg19", 5), ("mm10", 7)):
                for name, v in (("data", [value]), ("indices", [1]), ("indptr", [0, 0, 1]), ("shape", [2, 2]),
                                ("barcodes", [b"c1", b"c2"]), ("genes", [b"E1", b"E2"]),
                                ("gene_names", [b"ONE", b"TWO"])):
                    f[f"{genome}/{name}"] = v
        with self.assertRaisesRegex(ValueError, "hg19, mm10"):
            db.read_10x_h5(path)
        self.check(db.read_10x_h5(path, genome="mm10"), ["c1", "c2"], ["E1", "E2"], [[0, 0], [0, 7]], "scrna")


class MicrobiomeTests(ReaderCase):
    samples, otus, values = ["S1", "S2", "S3"], ["OTU1", "OTU2"], [[12, 0], [0, 40], [3, 0]]
    taxa = ["k__Bacteria; p__Firmicutes; g__Lactobacillus", "k__Bacteria; p__Bacteroidetes"]

    def test_biom_json(self):
        s = db.read_biom(EX / "table_json.biom")
        self.check(s, self.samples, self.otus, self.values, "microbiome")
        self.assertEqual(s.features.taxonomy.tolist(), self.taxa)
        self.assertEqual(s.obs.site.tolist(), ["gut", "gut", "skin"])
        # Columns of the metadata file are added to those of the BIOM file, and replace those with the same name.
        meta = self.write("m.csv", "id,age,site\nS3,5,a\nS1,3,b\nS2,4,c\n")
        self.assertEqual(db.read_biom(EX / "table_json.biom", metadata=meta).obs.to_dict("list"),
                         {"age": [3, 4, 5], "site": ["b", "c", "a"]})
        meta = self.write("m.csv", "id,age\nS3,5\nS1,3\nS2,4\n")
        self.assertEqual(list(db.read_biom(EX / "table_json.biom", metadata=meta).obs), ["site", "age"])
        text = (EX / "table_json.biom").read_text().replace('"sparse"', '"dense"')
        dense = text.replace("[[0, 0, 12], [0, 2, 3], [1, 1, 40]]", "[[12, 0, 3], [0, 40, 0]]")
        self.assertTrue(db.read_biom(self.write("dense.biom", dense)).matrix.equals(s.matrix))

    @unittest.skipUnless(has("h5py"), "h5py not installed")
    def test_biom_hdf5(self):
        s = db.read_biom(EX / "table_hdf5.biom")
        self.check(s, self.samples, self.otus, self.values, "microbiome")
        self.assertEqual(s.features.taxonomy.tolist(), self.taxa)
        self.assertEqual(s.obs.site.tolist(), ["gut", "gut", "skin"])
        with self.assertRaisesRegex(ValueError, "observation/matrix"):
            db.read_biom(EX / "tenx.h5")

    def test_qiime2_export(self):
        q = EX / "qiime2"
        s = db.read_biom(q / "feature-table.tsv", taxonomy=q / "taxonomy.tsv", metadata=q / "metadata.tsv")
        self.check(s, self.samples, self.otus, self.values, "microbiome")
        self.assertEqual(s.features.taxonomy.tolist(), self.taxa)
        self.assertEqual(s.obs.age.tolist(), [31.5, 40, 50])  # In the order of the table; the row of types is gone.
        # The classic table has the taxonomy as its last column.
        path = self.write("otu.txt", "#OTU ID\tS1\tS2\ttaxonomy\nO1\t1\t2\tk__Bacteria\n")
        classic = db.read_biom(path)
        self.check(classic, ["S1", "S2"], ["O1"], [[1], [2]], "microbiome")
        self.assertEqual(classic.features.taxonomy.tolist(), ["k__Bacteria"])
        with self.assertRaisesRegex(ValueError, "None of the features"):
            db.read_biom(path, taxonomy=q / "taxonomy.tsv")
        with self.assertRaisesRegex(ValueError, "qiime tools export"):
            db.read_biom("table.qza")


@unittest.skipUnless(has("flowio") and hasattr(__import__("flowio").FlowData, "as_array"), "flowio 1.4 not installed")
class CytometryTests(ReaderCase):
    def test_fcs(self):
        s = db.read_fcs(EX / "fcs")
        top = 10 ** (4 * 1023 / 1024)
        # FSC has a gain of 2, CD3 and IFN-gamma have log amplifiers, and the time step is 0.1 seconds. The second
        # file has the channels in another order.
        self.check(s, ["tube_1_1", "tube_1_2", "tube_1_3", "tube_1_4", "tube_2_1", "tube_2_2"],
                   ["FSC-A", "CD3", "IFNγ", "Time"],
                   [[50, 1, 100, 0], [100, 10, 10, 1], [150, 100, 1, 2], [200, 1000, top, 3], [500, 100, 10, 0.5],
                    [450, top, 1, 0.6]], None)
        self.assertEqual(s.obs.file.tolist(), ["tube_1"] * 4 + ["tube_2"] * 2)
        self.assertEqual(s.features.channel.tolist(), ["FSC-A", "FL1-H", "FL2-H", "Time"])
        few = db.read_fcs(EX / "fcs", events=2)
        self.assertTrue(few.matrix.equals(s.matrix.iloc[[0, 2, 4, 5]]))

    def test_other_panels_are_refused(self):
        shutil.copy(EX / "fcs/tube_1.fcs", self.folder / "a.fcs")
        (self.folder / "b.fcs").write_bytes((EX / "fcs/tube_1.fcs").read_bytes().replace(b"FL2-H", b"FL3-H"))
        with self.assertRaisesRegex(ValueError, "b and a differ in: FL2-H, FL3-H"):
            db.read_fcs(self.folder)
        self.write("c.fcs", "not an FCS file")
        with self.assertRaisesRegex(ValueError, "c.fcs cannot be read"):
            db.read_fcs(self.folder / "c.fcs")


if __name__ == "__main__":
    unittest.main()
