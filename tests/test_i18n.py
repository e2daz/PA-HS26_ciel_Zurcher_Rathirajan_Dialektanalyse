"""Tests for the translation files and the t() helper (DIAL-30)."""

import re
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIS_DIR = PROJECT_ROOT / "visualization"
sys.path.insert(0, str(VIS_DIR))

import i18n  # noqa: E402

# Keys the code builds at run time, e.g. t(f"tabs.{key}"); each entry lists every value the f-string can take.
_TABS = ("overview", "levenshtein", "regions", "occurrences")
_SIDES = ("reference", "dat")
_DYNAMIC_KEYS = {
    "tabs.{key}": [f"tabs.{key}" for key in _TABS],
    "tabs.{key}_{side}": [f"tabs.{key}_{side}" for key in _TABS for side in _SIDES],
    "search.side_{side}": [f"search.side_{side}" for side in _SIDES],
    "search.box_{search_side}": [f"search.box_{side}" for side in _SIDES],
    "search.box_{search_side}_help": [f"search.box_{side}_help" for side in _SIDES],
    "search.word_{side}": [f"search.word_{side}" for side in _SIDES],
    "search.word_{search_side}": [f"search.word_{side}" for side in _SIDES],
    "search.goal_{search_side}": [f"search.goal_{side}" for side in _SIDES],
    "counts.{search_side}_words": [f"counts.{side}_words" for side in _SIDES],
    "examples.type_{kind}": ["examples.type_lexical", "examples.type_phonetic"],
    "overview.open_title_{open_side}": [f"overview.open_title_{side}" for side in _SIDES],
    "overview.open_help_{open_side}": [f"overview.open_help_{side}" for side in _SIDES],
    "levenshtein.rank_{rank_by}": ["levenshtein.rank_tfidf", "levenshtein.rank_count", "levenshtein.rank_similarity"],
    "regions.values_{option}": ["regions.values_count", "regions.values_share"],
    "occurrences.show_{option}": ["occurrences.show_all", "occurrences.show_dit_differs",
                                  "occurrences.show_models_differ"],
    "explorer.search_in_{option}": [f"explorer.search_in_{option}" for option in ("all", "reference", "dit", "dat")],
    "explorer.term_{text}": [f"explorer.term_{text}" for text in ("reference", "dit", "dat")],
    "explorer.term_{text}_help": [f"explorer.term_{text}_help" for text in ("reference", "dit", "dat")],
    "about.graph_{node}": [f"about.graph_{node}" for node in ("audio", "dat", "dit", "ref", "align", "compare")],
    "about.ds_row_{row}": [f"about.ds_row_{row}" for row in ("sentences", "no_preterite", "speakers", "regions",
                                                             "balanced")],
    "graph.{key}": [f"graph.{key}" for key in ("no_variants", "summary", "edge_tooltip", "hidden", "show_again",
                                               "png_failed", "ring_distance", "node_distance", "node_alignments",
                                               "node_similarity", "node_regions")],
}
# Keys passed around as values instead of directly to t(): the table count captions (`count_key`), the About
# page's cards and the regional chart's model labels.
_INDIRECT_KEYS = ["occurrences.count", "explorer.count", "about.page_word_analysis", "about.page_corpus_explorer",
                  "about.page_regional_distance", "regional.model_dat", "regional.model_dit"]

# t("key"), plus the graph's _attr("key") and _help_icon("key"), which call t() themselves.
_T_CALL = re.compile(r"""\b(?:t|_attr|_help_icon)\(\s*(f?)(["'])(.+?)\2""")


def _keys_used_in_code() -> set[str]:
    keys = set(_INDIRECT_KEYS)
    for path in VIS_DIR.rglob("*.py"):
        for is_fstring, _, key in _T_CALL.findall(path.read_text(encoding="utf-8")):
            if is_fstring:
                if key not in _DYNAMIC_KEYS:
                    raise AssertionError(f"{path.name}: add t(f\"{key}\") to _DYNAMIC_KEYS")
                keys.update(_DYNAMIC_KEYS[key])
            else:
                keys.add(key)
    return keys


class TestLocaleFiles(unittest.TestCase):
    def setUp(self):
        self.en = i18n.translations("en")
        self.de = i18n.translations("de")

    def test_both_files_have_the_same_keys(self):
        self.assertEqual(sorted(set(self.en) - set(self.de)), [], "missing in de.json")
        self.assertEqual(sorted(set(self.de) - set(self.en)), [], "missing in en.json")

    def test_placeholders_match(self):
        for key, text in self.en.items():
            with self.subTest(key=key):
                self.assertEqual(i18n.placeholders(self.de[key]), i18n.placeholders(text))

    def test_no_empty_texts(self):
        for language, texts in (("en", self.en), ("de", self.de)):
            for key, text in texts.items():
                with self.subTest(language=language, key=key):
                    self.assertTrue(text.strip())

    def test_every_key_used_in_the_code_exists(self):
        self.assertEqual(sorted(_keys_used_in_code() - set(self.en)), [])

    def test_no_unused_keys(self):
        self.assertEqual(sorted(set(self.en) - _keys_used_in_code()), [])


class TestTranslate(unittest.TestCase):
    def test_translates_and_formats(self):
        self.assertEqual(i18n.translate("counts.alignments", "de", n="12"), "12 Alignments")
        self.assertEqual(i18n.translate("search.dat_title", "en", word="jetzt"), "DAT word: jetzt")

    def test_missing_german_key_falls_back_to_english(self):
        english = {"only.english": "Only English"}
        with mock.patch.object(i18n, "translations", lambda language: english if language == "en" else {}):
            self.assertEqual(i18n.translate("only.english", "de"), "Only English")

    def test_broken_german_placeholder_falls_back_to_english(self):
        texts = {"en": {"k": "{n} items"}, "de": {"k": "{anzahl} Stück"}}
        with mock.patch.object(i18n, "translations", lambda language: texts[language]):
            self.assertEqual(i18n.translate("k", "de", n=3), "3 items")

    def test_unknown_key_comes_back_unchanged(self):
        self.assertEqual(i18n.translate("no.such.key", "de"), "no.such.key")

    def test_unknown_language_uses_english(self):
        self.assertEqual(i18n.translate("nav.about", "fr"), "About")

    def test_all_translations(self):
        self.assertEqual(i18n.all_translations("tabs.overview"), {"Overview", "Übersicht"})


if __name__ == "__main__":
    unittest.main()
