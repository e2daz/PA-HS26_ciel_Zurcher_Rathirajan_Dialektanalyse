"""Tests for the whole-sentence corpus search (DIAL-36)."""

import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "domain"))

from corpus_search import (  # noqa: E402
    MODELS_DIFFER_COLUMN, build_sentence_table, contains_mask, filter_sentences, normalize_transcript,
    region_breakdown, term_counts,
)


def _sentences():
    return pd.DataFrame([
        {"path": "a", "dialect_region": "Zürich", "canton": "ZH", "reference": "Das Haus ist alt.",
         "dit_hypothesis": "Das Haus ist alt.", "dat_hypothesis": "das haus ist alt"},
        {"path": "b", "dialect_region": "Bern", "canton": "BE", "reference": "Er fährt zum Spital.",
         "dit_hypothesis": "Er fährt zum Spital.", "dat_hypothesis": "er fährt ins spital"},
        {"path": "c", "dialect_region": "Bern", "canton": "BE", "reference": "Nun gehen wir.",
         "dit_hypothesis": None, "dat_hypothesis": "jetzt gehen wir"},
    ])


class TestContainsMask(unittest.TestCase):
    def test_case_insensitive_substring_across_columns(self):
        texts = pd.DataFrame({"x": ["Haus", "Maus", None], "y": ["", "HAUSE", "nichts"]})

        self.assertEqual(contains_mask(texts, "haus").tolist(), [True, True, False])

    def test_blank_search_keeps_every_row(self):
        texts = pd.DataFrame({"x": ["a", None]})

        self.assertEqual(contains_mask(texts, "  ").tolist(), [True, True])

    def test_search_is_literal_not_a_regex(self):
        texts = pd.DataFrame({"x": ["a.b", "axb"]})

        self.assertEqual(contains_mask(texts, "a.b").tolist(), [True, False])


class TestNormalizeTranscript(unittest.TestCase):
    def test_ignores_case_punctuation_and_spacing(self):
        normalized = normalize_transcript(pd.Series(["Das Haus, ist  alt.", "das haus ist alt"]))

        self.assertEqual(normalized[0], normalized[1])

    def test_follows_the_tokenizer_rules_for_sharp_s_and_percent(self):
        self.assertEqual(normalize_transcript(pd.Series(["Strasse 6%", None])).tolist(),
                         ["strasse 6 prozent", ""])
        self.assertEqual(normalize_transcript(pd.Series(["Straße"])).tolist(), ["strasse"])


class TestFilterSentences(unittest.TestCase):
    def setUp(self):
        self.table = build_sentence_table(_sentences())

    def paths(self, **kwargs):
        return filter_sentences(self.table, **kwargs)["path"].tolist()

    def test_build_keeps_the_input_and_flags_differing_transcripts(self):
        self.assertEqual(len(self.table), 3)
        self.assertEqual(self.table["reference"].tolist(), _sentences()["reference"].tolist())
        self.assertEqual(self.table[MODELS_DIFFER_COLUMN].tolist(), [False, True, True])

    def test_empty_search_keeps_every_sentence(self):
        self.assertEqual(self.paths(), ["a", "b", "c"])
        self.assertEqual(self.paths(search=" "), ["a", "b", "c"])

    def test_search_is_a_case_insensitive_substring_of_any_text(self):
        self.assertEqual(self.paths(search="SPITAL"), ["b"])
        self.assertEqual(self.paths(search="jetzt"), ["c"])
        self.assertEqual(self.paths(search="au"), ["a"])

    def test_search_can_be_limited_to_some_texts(self):
        self.assertEqual(self.paths(search="ins", search_in=["dat_hypothesis"]), ["b"])
        self.assertEqual(self.paths(search="ins", search_in=["reference", "dit_hypothesis"]), [])

    def test_unknown_search_column_raises(self):
        with self.assertRaises(ValueError):
            filter_sentences(self.table, search="x", search_in=["canton"])

    def test_metadata_filters(self):
        self.assertEqual(self.paths(filters={"dialect_region": ["Bern"]}), ["b", "c"])
        self.assertEqual(self.paths(filters={"dialect_region": ["Bern"], "canton": []}), ["b", "c"])
        self.assertEqual(self.paths(filters={"canton": ["ZH"]}, search="spital"), [])

    def test_models_differ_only(self):
        self.assertEqual(self.paths(models_differ_only=True), ["b", "c"])
        self.assertEqual(self.paths(models_differ_only=True, search="haus"), [])


class TestSummary(unittest.TestCase):
    def setUp(self):
        self.table = build_sentence_table(_sentences())

    def test_term_counts_per_text_ignoring_case_and_inside_words(self):
        table = build_sentence_table(pd.DataFrame([
            {"reference": "Das Haus und das Krankenhaus.", "dit_hypothesis": "HAUS", "dat_hypothesis": None},
        ]))

        self.assertEqual(term_counts(table, " haus "),
                         {"reference": 2, "dit_hypothesis": 1, "dat_hypothesis": 0})

    def test_term_counts_are_literal_and_zero_for_a_blank_search(self):
        self.assertEqual(term_counts(self.table, "."), {"reference": 3, "dit_hypothesis": 2, "dat_hypothesis": 0})
        self.assertEqual(term_counts(self.table, ""), {"reference": 0, "dit_hypothesis": 0, "dat_hypothesis": 0})

    def test_region_breakdown_counts_matches_against_each_region(self):
        matches = filter_sentences(self.table, search="spital")
        breakdown = region_breakdown(matches, self.table)

        self.assertEqual(breakdown.to_dict("records"), [
            {"dialect_region": "Bern", "matches": 1, "sentences": 2, "share": 50.0},
            {"dialect_region": "Zürich", "matches": 0, "sentences": 1, "share": 0.0},
        ])

    def test_region_breakdown_of_any_column(self):
        breakdown = region_breakdown(self.table, self.table, column="canton")

        self.assertEqual(breakdown["share"].tolist(), [100.0, 100.0])


if __name__ == "__main__":
    unittest.main()
