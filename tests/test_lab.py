import json
import tempfile
import unittest
from pathlib import Path

from leaselab.evals import Config, compare, has_fact, label, report, run, section_matches
from leaselab.llm import CacheMiss, CachedModel, ScriptedModel
from leaselab.stats import cohen_kappa, wilson

ROOT = Path(__file__).resolve().parents[1]
SET = ROOT / "data" / "public" / "sample-lease.qa.jsonl"
DOCS = ROOT / "data" / "public"


class QuoteFirstClause:
    """A stand-in model: answers every question with the top clause's opening words.
    Not smart, just deterministic, so the whole lab can be exercised offline."""
    name = "quote-first"

    def __init__(self):
        self.last_usage = {}

    def complete(self, system, user):
        import re
        self.last_usage = {"input_tokens": len(user) // 4, "output_tokens": 40, "ms": 5}
        m = re.search(r"\[(C\d+)\] \(page \d+\) (.+)", user)
        cid, text = m.group(1), m.group(2)
        quote = " ".join(text.split()[:8])
        return json.dumps({"status": "answered", "answer": text, "citations": [{"clause": cid, "quote": quote}]})


class Stats(unittest.TestCase):
    def test_wilson_interval_is_honest_about_small_samples(self):
        lo, hi = wilson(29, 30)
        self.assertLess(lo, 0.85)  # 29/30 is not proof of ~97%
        self.assertGreater(hi, 0.98)
        self.assertEqual(wilson(0, 0), (0.0, 0.0))

    def test_kappa(self):
        self.assertEqual(cohen_kappa([True, False, True, False], [True, False, True, False]), 1.0)
        self.assertLess(cohen_kappa([True, True, False, False], [True, False, True, False]), 0.1)


class Scoring(unittest.TestCase):
    def test_section_and_fact_matching(self):
        self.assertTrue(section_matches("12. Renewal", "12"))
        self.assertFalse(section_matches("12. Renewal", "1"))
        self.assertTrue(section_matches("Signatures", "Signatures"))
        self.assertTrue(has_fact("Rent is $2450 a month", "2,450"))
        self.assertTrue(has_fact("within thirty days", "30|thirty"))
        self.assertFalse(has_fact("within ten days", "30|thirty"))

    def test_retrieval_only_run_is_deterministic(self):
        a = run(SET, DOCS, Config())
        b = run(SET, DOCS, Config())
        self.assertEqual([r["label"] for r in a["rows"]], [r["label"] for r in b["rows"]])
        self.assertEqual(a["summary"]["retrieval_recall"]["n"], 30)

    def test_full_run_labels_every_kind_of_failure(self):
        res = run(SET, DOCS, Config(), model=QuoteFirstClause())
        labels = {r["id"]: r["label"] for r in res["rows"]}
        unanswerable = [r for r in res["rows"] if not r["answerable"]]
        # When nothing relevant is retrieved, the app says "not stated" without asking the model.
        for r in unanswerable:
            if not r["retrieved"]:
                self.assertEqual(r["status"], "not_stated")
        # A model that always answers must be caught hallucinating whenever it is asked.
        asked = [r for r in unanswerable if r["retrieved"]]
        self.assertTrue(asked)
        self.assertTrue(all(labels[r["id"]] == "hallucination" for r in asked))
        self.assertLess(res["summary"]["refusal_accuracy"]["value"], 1.0)
        self.assertGreater(res["summary"]["cost"]["input_tokens"], 0)
        self.assertIn("### Failures", report(res))


class Regression(unittest.TestCase):
    def test_compare_flags_drops_and_lists_changed_questions(self):
        base = run(SET, DOCS, Config(name="base"))
        worse = run(SET, DOCS, Config(name="worse", k=1, synonyms=False, max_chars=300))
        cmp = compare(base, worse)
        self.assertTrue(cmp["regressed"])
        self.assertTrue(cmp["flips"]["newly_failing"])
        self.assertFalse(compare(base, base)["regressed"])


class Cache(unittest.TestCase):
    def test_replies_are_saved_and_reused(self):
        with tempfile.TemporaryDirectory() as d:
            inner = ScriptedModel(["first reply"])
            m = CachedModel(inner, d, name="t")
            self.assertEqual(m.complete("sys", "hello"), "first reply")
            self.assertEqual(m.complete("sys", "hello"), "first reply")  # second call served from disk
            self.assertEqual((m.hits, m.misses, len(inner.calls)), (1, 1, 1))

    def test_cache_only_mode_never_calls_a_model(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(CacheMiss):
                CachedModel(None, d, mode="only", name="t").complete("sys", "uncached prompt")


if __name__ == "__main__":
    unittest.main()
