import importlib.util
from pathlib import Path
import re
import socket
import sys
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np
import pandas as pd

import deepbatch as db
from deepbatch import suggest
from deepbatch.registry import DATA_TYPES, _shipped

HAS_MPL = importlib.util.find_spec("matplotlib") is not None
RESULTS = Path(__file__).parents[1] / "benchmarks" / "correction_benchmark_results.csv"
BULK = RESULTS.with_name("bulk_benchmark_results.csv")


class RegistryTests(unittest.TestCase):
    def test_every_method_says_who_to_cite_and_when_it_suits(self):
        t, papers = db.list_methods(), _shipped("references.json")
        self.assertEqual(set(t.python) | set(t.r), {"native", "wrapper", "absent"})
        self.assertEqual(set(papers), set(t.doi) - {""})
        for m in t.itertuples():
            with self.subTest(m.id):
                self.assertRegex(m.use_when, r"^Suits [^.]+(\.\d[^.]*)?\.$")
                self.assertRegex(m.avoid_when, r"^[A-Z][^.]+\.$")
                self.assertEqual(m.doi == "", m.cite in ("deepbatch", "Standard practice"))
                if m.doi:
                    people, year, journal = re.fullmatch(r"(.+?) (\d{4}), (.+)", m.cite).groups()
                    text = papers[m.doi]["text"]
                    self.assertTrue(text.startswith(re.split(" et al| and ", people)[0] + " "))
                    self.assertEqual(text.split(" (")[0].endswith("et al.") or text.split(" (")[0].count(", ") > 1,
                                     people.endswith("et al."))
                    self.assertIn(f"({year}). ", text)
                    self.assertIn(journal, text)
                    self.assertTrue(text.endswith(f". https://doi.org/{m.doi}"))
                    self.assertIn(f"doi = {{{m.doi}}}", papers[m.doi]["bibtex"])

    def test_absent_methods_are_left_out_on_request(self):
        t = db.list_methods()
        self.assertEqual(set(db.list_methods(available=True).id), set(t.id[t.python != "absent"]))
        self.assertEqual(set(db.list_methods(available=False).id), set(t.id[t.python == "absent"]))

    def test_references_come_once_and_need_no_network(self):
        with mock.patch.object(socket, "socket", side_effect=AssertionError("network used")):
            out = db.cite_methods(["ruvg", "ruvseq", "combat", "drift", "center_mean", "zscore"]).split("\n")
            bib = db.cite_methods(db.list_methods().id, bibtex=True)
        self.assertEqual(len(out), 4)
        self.assertTrue(out[0].startswith("Risso D, Ngai J, Speed TP, Dudoit S (2014). Normalization of RNA-seq data"))
        self.assertTrue(out[1].endswith("https://doi.org/10.1093/biostatistics/kxj037"))
        self.assertEqual(out[2:], ["drift: part of deepbatch itself. Cite the package and its version.",
                                   "center_mean, zscore: standard practice, without a paper to cite."])
        self.assertEqual(db.cite_methods("combat"), out[1])
        keys = re.findall(r"^@(?:article|incollection)\{([A-Za-z]+\d{4}[a-z]?),$", bib, re.M)
        self.assertEqual(len(keys), len(_shipped("references.json")))
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(bib.count("{"), bib.count("}"))
        with self.assertRaisesRegex(ValueError, "Unknown methods: combatt"):
            db.cite_methods(["combat", "combatt"])

    @unittest.skipUnless(HAS_MPL, "matplotlib not installed")
    def test_report_cites_the_methods_it_used(self):
        d = db.simulate({"batches": 2, "features": 20, "confounding": 0.4}, seed=5).observed

        def combat(data, batch, protected):
            return data - data.groupby(batch).transform("mean")

        def written(obs, **options):
            with tempfile.TemporaryDirectory() as folder, mock.patch.object(sys.modules["deepbatch.report"], "plots"), \
                    mock.patch.object(sys.modules["deepbatch.report"], "_svg", return_value="<svg></svg>"):
                db.report(d.matrix, obs, Path(folder) / "r.html", permutations=19, **options)
                text = (Path(folder) / "r.html").read_text(encoding="utf-8")
            return text.split("<h2>Methods text</h2>")[1].split("<h2>References</h2>")

        doi, cite = (db.list_methods().set_index("id")[c] for c in ("doi", "cite"))
        tied = d.obs.assign(group=d.obs.batch).drop(columns="reference")
        compared = {"pcr", "dispersion", "silhouette", "feature_scale", "limma", "combat", "shrink", "ratio"}
        # Where batch and group overlap completely, most methods cannot run and are not cited. A user's own function
        # has no paper, whatever its name.
        for obs, options, used in ((d.obs, {}, compared), (d.obs, {"method": "qc_drift"}, compared | {"qc_drift"}),
                                   (tied, {}, {"silhouette", "feature_scale"}),
                                   (tied, {"method": combat}, {"silhouette", "feature_scale"})):
            paragraph, references = written(obs, protected="group", **options)
            links = re.findall(r'<a href="https://doi\.org/([^"]+)">https://doi\.org/\1</a></li>', references)
            self.assertEqual(sorted(links), sorted({doi[i] for i in used}))
            cited = {i for i in cite.index if doi[i] and cite[i].split(",")[0] + ")" in paragraph}
            self.assertEqual({doi[i] for i in cited}, {doi[i] for i in used})
        self.assertIn("&#x27;combat&#x27; (User-supplied function)", paragraph)
        self.assertNotIn("permutation", paragraph)


class AdviceTests(unittest.TestCase):
    def setUp(self):
        self.obs = pd.DataFrame({"batch": ["A"] * 12 + ["B"] * 12, "group": ["x", "y"] * 12},
                                [f"s{i}" for i in range(24)])
        self.tied = self.obs.assign(group=self.obs.batch)
        self.refs = [i % 12 < 4 for i in range(24)]

    def advise(self, obs, data, **options):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            return db.suggest_methods(obs, data, **options), [str(w.message) for w in seen]

    def test_advice_agrees_with_auto_and_every_call_runs(self):
        s = db.simulate({"batches": 3, "features": 30, "subjects_per_batch": 16, "confounding": 0.4}, seed=2).observed
        x, controls, seen = s.matrix, list(s.matrix)[:5], set()
        obs = s.obs.assign(order=s.obs.sort_values(["batch", "order"]).assign(i=range(len(s.obs))).i)
        for table, data in ((obs, "metabolomics"), (obs.assign(group=obs.batch), "metabolomics"),
                            (obs.rename(columns={"batch": "Run day", "order": "place"}), "proteomics")):
            named = dict(batch="Run day", order="place") if "place" in table else {}
            advice, _ = self.advise(table, data, protected="group", controls=controls, **named)
            pick = db.correct(x, table, protected="group", batch=named.get("batch", "batch"))
            self.assertEqual(advice.id[0], pick.method)
            for r in advice[advice.package == ""].itertuples():
                call = r.run_with.replace('"waveica"', '"waveica", components=4')  # Fewer than usual, to be quick.
                out = eval(call, {}, dict(x=x, obs=table, controls=controls, correct=db.correct))
                self.assertEqual((out.method, out.settings["protected"]), (r.id, ["group"]))
                seen.add(r.id)
        self.assertEqual(seen, {"shrink", "drift", "combat", "limma", "ruvg", "waveica", "ratio", "qc_drift"})

    def test_advice_follows_the_design(self):
        def ids(obs, data="metabolomics", **options):
            return list(self.advise(obs, data, **{"protected": "group", **options})[0].id)
        order = range(24)
        self.assertEqual(ids(self.obs), ["shrink", "combat", "limma"])
        self.assertEqual(ids(self.obs.iloc[:13]), ["shrink", "limma"])
        self.assertEqual(ids(self.tied.assign(reference=self.refs)), ["ratio"])
        self.assertEqual(ids(self.obs.assign(reference=self.refs, order=order)),
                         ["shrink", "drift", "combat", "limma", "waveica", "ratio", "qc_drift"])
        self.assertEqual(ids(self.obs, "rnaseq", controls=["g"]), ["shrink", "combat", "limma", "combat_seq", "ruvseq", "ruvg"])
        with self.assertRaisesRegex(ValueError, "No method can separate them. Add bridging samples"):
            ids(self.tied)
        self.assertEqual(ids(self.tied.assign(sample=[f"p{i % 20}" for i in range(24)])), ["ruv3"])
        with self.assertRaisesRegex(ValueError, "more than 30 in every batch"):
            ids(self.obs, "scrna")
        with self.assertRaisesRegex(ValueError, "Unknown data type 'dna'"):
            ids(self.obs, "dna")
        with self.assertRaisesRegex(ValueError, "not found in obs: sex"):
            ids(self.obs, protected=["group", "sex"])

    def test_advice_says_what_it_rests_on(self):
        for data in (*DATA_TYPES, "generic"):
            obs = pd.concat([self.obs.assign(reference=True)] * 10, ignore_index=True)
            try:
                advice, _ = self.advise(obs, data, protected="group")
            except ValueError as exc:  # No method for this type runs from Python.
                self.assertIn("No suitable method", str(exc))
                continue
            ours = advice.evidence.str.startswith("deepbatch benchmark")
            self.assertTrue((ours | advice.evidence.str.contains(", not our benchmark: .*https://doi.org/10")).all())
            self.assertFalse(ours.any() and data in suggest.CELLS)
            other = data not in suggest.TESTED
            self.assertTrue((advice.evidence[ours].str.contains("Your data type is not part of it") == other).all())
        advice, hints = self.advise(self.obs.assign(group="x", order=[i % 12 for i in range(24)],
                                                    sample=[i % 12 if i % 12 < 2 else i for i in range(24)]),
                                    "metabolomics")
        self.assertIn("No protected covariates were named", advice.watch_for[0])
        self.assertRegex(" ".join(hints), "holds repeats.*Some samples were measured in every batch: 0, 1")

    @unittest.skipUnless(RESULTS.exists(), "benchmark results are not part of the installed package")
    def test_statements_about_our_benchmark_are_true(self):
        t = pd.read_csv(RESULTS)
        bulk = pd.read_csv(BULK)
        error = bulk[bulk.part == "error"].pivot(index="method", columns="setting", values="value")
        both = np.log(error).mean(axis=1).drop("none").sort_values()
        self.assertEqual(list(both.index[:2]), ["shrink", "combat"])
        self.assertLess(error.real["limma"], 1.05 * error.real["combat"])
        self.assertGreater(error.simulated["limma"], 1.1 * error.simulated["combat"])
        drift = bulk[bulk.part == "drift relative to shrink"].set_index("setting")
        self.assertLess(drift.high["values drift"], 1)
        self.assertLess(abs(drift.value["no drift"] - 1), 0.01)
        same = bulk[bulk.part.str.contains("error, same studies as")]
        same = np.log(same.pivot(index="part", columns="method", values="value"))
        for m in ("recombat", "harman", "combat_seq", "combat_ref", "mmuphin", "conqur"):  # On the studies they suit.
            here = same.loc[same[m].notna()].mean()
            self.assertLess(here["shrink"], here[m], m)
            self.assertLess(here["combat"], here[m] + 0.03 * (m == "recombat"), m)
        rsd = t[t.part == "RSD of hidden materials (%)"].pivot(index="method", columns="setting", values="value")
        combat = t[(t.method == "combat") & t.setting.isin(["ff4 rsd", "threebatch rsd"])].value.to_numpy()
        self.assertTrue((rsd.loc[["ratio", "qc_drift"]] < rsd.loc["none"]).all(axis=None))
        self.assertTrue((rsd.loc[["ratio", "qc_drift"]] > rsd.loc["none"] * combat).all(axis=None))
        self.assertEqual(rsd.threebatch.drop(["none", "waveica"]).idxmin(), "serrf")
        self.assertEqual(rsd.ff4["serrf"], rsd.ff4["none"])  # Too few QC samples there, so it refused.


if __name__ == "__main__":
    unittest.main()
