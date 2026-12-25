import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

import deepbatch as db


class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        d = db.simulate({"batches": 3, "features": 30, "subjects_per_batch": 12}, seed=2).observed
        cls.x, cls.obs = d.matrix, d.obs[["batch", "group"]]
        cls.x.T.to_csv(Path(cls.folder.name) / "x.csv")
        cls.x.to_csv(Path(cls.folder.name) / "rows.tsv", sep="\t")
        cls.obs.to_csv(Path(cls.folder.name) / "s.csv")

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def run_command(self, *args, code=0):
        got = subprocess.run([sys.executable, "-m", "deepbatch", *args], cwd=self.folder.name, capture_output=True, text=True)
        self.assertEqual(got.returncode, code, got.stderr)
        self.assertNotIn("Traceback", got.stderr)
        return got

    def read(self, name, **options):
        return pd.read_csv(Path(self.folder.name) / name, index_col=0, **options)

    def test_correct_equals_the_function(self):
        want = db.correct(self.x, self.obs, protected="group").matrix
        said = self.run_command("correct", "x.csv", "s.csv", "--protect", "group", "-o", "a.csv").stderr
        self.assertIn("Corrected with 'shrink'", said)
        np.testing.assert_allclose(self.read("a.csv").T.loc[want.index], want)
        self.run_command("correct", "rows.tsv", "s.csv", "--rows", "--protect", "group", "-o", "b.tsv")
        np.testing.assert_allclose(self.read("b.tsv", sep="\t").loc[want.index], want)

    def test_detect_and_methods(self):
        self.assertIn("omnibus_p", self.run_command("detect", "x.csv", "s.csv", "--protect", "group").stdout)
        self.run_command("detect", "x.csv", "s.csv", "--tests", "mmd", "anosim", "-o", "t.csv")
        self.assertEqual(set(self.read("t.csv").index), {"mmd", "anosim"})
        self.assertIn("combat", self.run_command("methods", "--task", "correct").stdout)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib not installed")
    def test_report(self):
        self.run_command("report", "x.csv", "s.csv", "--protect", "group", "-o", "r.html")
        self.assertIn("Batch effect", (Path(self.folder.name) / "r.html").read_text())

    def test_mistakes_get_one_clear_line(self):
        for args, message in ((("detect", "none.csv", "s.csv"), "none.csv"),
                              (("detect", "x.csv", "s.csv", "--batch", "plate"), "plate"),
                              (("correct", "x.csv", "s.csv", "--method", "magic"), "magic"),
                              (("detect", "x.csv", "x.csv"), "No metadata")):
            said = self.run_command(*args, code=1).stderr
            self.assertRegex(said.strip().splitlines()[-1], f"^deepbatch: .*{message}")
        self.run_command("detect", "x.csv", code=2)


HAS_MPL = importlib.util.find_spec("matplotlib") is not None
README = Path(__file__).parents[1] / "README.md"


@unittest.skipUnless(HAS_MPL and README.exists(), "needs matplotlib and the README")
class ReadmeTests(unittest.TestCase):
    def test_first_steps_run_as_printed(self):
        code = README.read_text().split("```python\n")[1].split("```")[0]
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as said:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                exec(code.replace("report.html", f"{folder}/report.html"), {})
            self.assertTrue((Path(folder) / "report.html").exists())
        self.assertIn("shrink", said.getvalue())


if __name__ == "__main__":
    unittest.main()
