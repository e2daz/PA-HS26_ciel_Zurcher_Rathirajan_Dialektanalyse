"""Tests for the per-occurrence alignment table (DIAL-29, DIAL-38)."""

import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "domain"))

from occurrence_table import (  # noqa: E402
    DELETION, DELETION_LABEL, EXACT_MATCH, INSERTION, INSERTION_LABEL, SHOW_DIT_DIFFERS, SHOW_MODELS_DIFFER,
    VARIANT, build_occurrence_table, filter_occurrences, words_by_frequency,
)


def _alignment(path, index, model, hypothesis, similarity, region="ZH", reference="das ist nicht gut"):
    return {
        "dataset": "STT4SG-350", "path": path, "reference_index": index, "model": model,
        "reference_word": "nicht", "hypothesis_word": hypothesis, "similarity": similarity,
        "dialect_region": region, "gender": "f", "age": "30-39", "reference": reference,
        "dit_hypothesis": f"dit {path}", "dat_hypothesis": f"dat {path}",
    }


def _word_rows():
    return pd.DataFrame([
        _alignment("a", 2, "dialect-ignorant", "nid", 0.6),
        _alignment("a", 2, "dialect-aware", "nicht", 1.0),
        # The same sentence contains the word twice: two occurrences.
        _alignment("a", 5, "dialect-ignorant", "nicht", 1.0),
        _alignment("a", 5, "dialect-aware", "nicht", 1.0),
        _alignment("b", 1, "dialect-ignorant", None, 0.0, region="BE", reference="nicht schon wieder"),
        _alignment("b", 1, "dialect-aware", "nid", 0.6, region="BE", reference="nicht schon wieder"),
    ])


class TestBuildOccurrenceTable(unittest.TestCase):
    def test_one_row_per_occurrence_with_both_models(self):
        table = build_occurrence_table(_word_rows(), "nicht")

        self.assertEqual(len(table), 3)
        self.assertEqual(table[["path", "reference_index"]].values.tolist(), [["a", 2], ["a", 5], ["b", 1]])
        self.assertEqual(table["dit_word"].tolist(), ["nid", "nicht", DELETION_LABEL])
        self.assertEqual(table["dat_word"].tolist(), ["nicht", "nicht", "nid"])
        self.assertEqual(table["dit_result"].tolist(), [VARIANT, EXACT_MATCH, DELETION])
        self.assertEqual(table["dat_similarity"].tolist(), [1.0, 1.0, 0.6])

    def test_sentence_metadata_is_attached(self):
        table = build_occurrence_table(_word_rows(), "nicht")

        self.assertEqual(table["dialect_region"].tolist(), ["ZH", "ZH", "BE"])
        self.assertEqual(table.loc[2, "reference"], "nicht schon wieder")
        self.assertEqual(table.loc[0, "dit_hypothesis"], "dit a")

    def test_empty_input_gives_empty_table(self):
        table = build_occurrence_table(_word_rows().iloc[0:0], "nicht")

        self.assertTrue(table.empty)


class TestFilterOccurrences(unittest.TestCase):
    def setUp(self):
        self.table = build_occurrence_table(_word_rows(), "nicht")

    def test_no_filters_keep_everything(self):
        self.assertEqual(len(filter_occurrences(self.table)), 3)

    def test_search_is_case_insensitive_across_sentences_and_words(self):
        self.assertEqual(filter_occurrences(self.table, search="SCHON")["path"].tolist(), ["b"])
        self.assertEqual(filter_occurrences(self.table, search="nid")["path"].tolist(), ["a", "b"])

    def test_blank_search_keeps_everything_and_search_is_trimmed(self):
        self.assertEqual(len(filter_occurrences(self.table, search="   ")), 3)
        self.assertEqual(filter_occurrences(self.table, search="  schon ")["path"].tolist(), ["b"])

    def test_search_matches_a_deleted_word_label_and_is_not_a_regex(self):
        self.assertEqual(filter_occurrences(self.table, search=DELETION_LABEL)["path"].tolist(), ["b"])
        self.assertTrue(filter_occurrences(self.table, search="n.d").empty)

    def test_search_combines_with_the_other_filters(self):
        self.assertEqual(filter_occurrences(self.table, search="nid", regions=["ZH"])["path"].tolist(), ["a"])

    def test_word_and_region_filters(self):
        self.assertEqual(len(filter_occurrences(self.table, dit_words=["nid", DELETION_LABEL])), 2)
        self.assertEqual(len(filter_occurrences(self.table, dat_words=["nicht"])), 2)
        self.assertEqual(filter_occurrences(self.table, regions=["BE"])["path"].tolist(), ["b"])

    def test_show_filters(self):
        self.assertEqual(filter_occurrences(self.table, show=SHOW_DIT_DIFFERS)["reference_index"].tolist(), [2, 1])
        self.assertEqual(filter_occurrences(self.table, show=SHOW_MODELS_DIFFER)["reference_index"].tolist(), [2, 1])

    def test_unknown_show_filter_raises(self):
        with self.assertRaises(ValueError):
            filter_occurrences(self.table, show="nonsense")

    def test_words_by_frequency(self):
        self.assertEqual(words_by_frequency(self.table, "dat_word"), ["nicht", "nid"])
        self.assertEqual(words_by_frequency(self.table, "dit_word"), [DELETION_LABEL, "nicht", "nid"])


def _dat_alignment(path, dat_index, model, other, similarity, region="ZH"):
    """An alignment of the DAT word "jetzt" at position `dat_index`.

    model="dialect-aware" is REF -> DAT: DAT is the hypothesis and `other` the reference word (None: the
    reference has no word there). model="dat-dit" is DAT -> DIT: DAT is the source and `other` the DIT word
    (None: DIT has no word there). `dat_index` is what `_data.word_alignments` derives from either row.
    """
    is_ref_dat = model == "dialect-aware"
    return {
        "dataset": "STT4SG-350", "path": path, "model": model, "dat_index": dat_index,
        "reference_word": other if is_ref_dat else "jetzt",
        "hypothesis_word": "jetzt" if is_ref_dat else other,
        "similarity": similarity, "dialect_region": region, "gender": "f", "age": "30-39",
        "reference": f"ref {path}", "dit_hypothesis": f"dit {path}", "dat_hypothesis": f"dat {path}",
    }


def _dat_word_rows():
    return pd.DataFrame([
        _dat_alignment("a", 0, "dialect-aware", "nun", 0.4),
        _dat_alignment("a", 0, "dat-dit", "jetz", 0.8),
        _dat_alignment("b", 3, "dialect-aware", "jetzt", 1.0, region="BE"),
        _dat_alignment("b", 3, "dat-dit", "jetzt", 1.0, region="BE"),
        # DAT wrote "jetzt" where DIT has no word (a deletion seen from DAT) ...
        _dat_alignment("c", 1, "dialect-aware", "jetzt", 1.0),
        _dat_alignment("c", 1, "dat-dit", None, 0.0),
        # ... and where the reference has no word (DAT inserted it).
        _dat_alignment("d", 2, "dialect-aware", None, 0.0),
        _dat_alignment("d", 2, "dat-dit", "jetzt", 1.0),
    ])


class TestDatAnchoredOccurrences(unittest.TestCase):
    def setUp(self):
        self.table = build_occurrence_table(_dat_word_rows(), "jetzt", anchor="dat")

    def test_one_row_per_dat_token_with_dit_and_reference(self):
        self.assertEqual(self.table[["path", "dat_index"]].values.tolist(), [["a", 0], ["b", 3], ["c", 1], ["d", 2]])
        self.assertEqual(self.table["dit_word"].tolist(), ["jetz", "jetzt", DELETION_LABEL, "jetzt"])
        self.assertEqual(self.table["ref_word"].tolist(), ["nun", "jetzt", "jetzt", INSERTION_LABEL])
        self.assertEqual(self.table["dat_word"].tolist(), ["jetzt"] * 4)
        self.assertEqual(self.table["dit_result"].tolist(), [VARIANT, EXACT_MATCH, DELETION, EXACT_MATCH])
        self.assertEqual(self.table["ref_result"].tolist(), [VARIANT, EXACT_MATCH, EXACT_MATCH, INSERTION])
        self.assertEqual(self.table["dit_similarity"].tolist(), [0.8, 1.0, 0.0, 1.0])
        self.assertEqual(self.table["dialect_region"].tolist(), ["ZH", "BE", "ZH", "ZH"])

    def test_dat_token_without_dit_word_counts_as_dit_differing_from_dat(self):
        self.assertEqual(filter_occurrences(self.table, dit_words=[DELETION_LABEL])["path"].tolist(), ["c"])
        self.assertEqual(filter_occurrences(self.table, show=SHOW_MODELS_DIFFER)["path"].tolist(), ["a", "c"])

    def test_filters_work_on_the_dat_table(self):
        self.assertEqual(filter_occurrences(self.table, ref_words=["nun"])["path"].tolist(), ["a"])
        self.assertEqual(filter_occurrences(self.table, show=SHOW_DIT_DIFFERS)["path"].tolist(), ["a", "c", "d"])
        self.assertEqual(filter_occurrences(self.table, search="NUN")["path"].tolist(), ["a"])

    def test_no_dit_and_no_reference_word_is_not_a_difference(self):
        # DAT wrote "jetzt" where neither the reference nor DIT has a word: "(deleted)" vs "(inserted)" are two
        # labels for the same thing, no word, so DIT and the reference don't differ there.
        rows = pd.concat([_dat_word_rows(), pd.DataFrame([
            _dat_alignment("e", 4, "dialect-aware", None, 0.0),
            _dat_alignment("e", 4, "dat-dit", None, 0.0),
        ])], ignore_index=True)
        table = build_occurrence_table(rows, "jetzt", anchor="dat")

        self.assertEqual(table.loc[table["path"] == "e", ["dit_word", "ref_word"]].values.tolist(),
                         [[DELETION_LABEL, INSERTION_LABEL]])
        self.assertEqual(filter_occurrences(table, show=SHOW_DIT_DIFFERS)["path"].tolist(), ["a", "c", "d"])
        # DIT still differs from DAT there: DAT has the word, DIT doesn't.
        self.assertEqual(filter_occurrences(table, show=SHOW_MODELS_DIFFER)["path"].tolist(), ["a", "c", "e"])

    def test_unknown_anchor_raises(self):
        with self.assertRaises(ValueError):
            build_occurrence_table(_dat_word_rows(), "jetzt", anchor="dit")


if __name__ == "__main__":
    unittest.main()
