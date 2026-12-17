"""Tests for Levenshtein ring graph data preparation."""

import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "domain"))

from lexicon_graph import build_levenshtein_ring_graph, default_edge_threshold, wrap_label


class TestLevenshteinRingGraph(unittest.TestCase):
    def test_builds_reference_rings_and_pairwise_edges(self):
        rows = pd.DataFrame({
            "hypothesis_word": ["hat", "mit", "hat", "nichts", None],
            "similarity": [0.5, 0.4, 0.6, 0.7, 0.1],
            "dialect_region": ["Zürich", "Bern", "Zürich", "Bern", "Bern"],
        })

        graph = build_levenshtein_ring_graph(
            rows,
            "nicht",
            tfidf_by_hypothesis={"mit": 0.3, "hat": 0.2, "nichts": 0.1},
        )

        self.assertEqual(graph["candidate_count"], 3)
        self.assertEqual(graph["shown_count"], 3)
        self.assertEqual(graph["nodes"][0]["label"], "nicht")
        self.assertEqual(graph["nodes"][1]["label"], "mit")
        self.assertEqual(graph["nodes"][1]["distance"], 3)
        self.assertEqual(graph["nodes"][2]["count"], 2)
        self.assertEqual(graph["nodes"][2]["region_counts"], {"Zürich": 2})
        self.assertEqual(len(graph["edges"]), 3)
        self.assertEqual(graph["max_edge_distance"], 5)

    def test_dit_words_around_a_dat_word(self):
        # DAT -> DIT rows of the DAT word "jetzt": the DAT word is the source, DIT's words the variants; the last
        # DAT token has no DIT word and is left out like a deletion.
        rows = pd.DataFrame({
            "reference_word": ["jetzt"] * 4,
            "hypothesis_word": ["nun", "nun", "jetzt", None],
            "similarity": [0.4, 0.5, 1.0, 0.0],
        })

        graph = build_levenshtein_ring_graph(rows, "jetzt", center_label="DAT", variant_label="DIT variants")

        self.assertEqual([node["label"] for node in graph["nodes"]], ["jetzt", "nun"])
        self.assertEqual(graph["nodes"][1]["count"], 2)
        self.assertEqual(graph["center_label"], "DAT")
        self.assertEqual(graph["variant_label"], "DIT variants")

    def test_uses_count_as_tie_breaker_and_limits_candidates(self):
        rows = pd.DataFrame({
            "hypothesis_word": ["aaa", "bbb", "bbb", "ccc"],
            "similarity": [0.2, 0.3, 0.4, 0.5],
        })

        graph = build_levenshtein_ring_graph(rows, "ref", top_n=2)

        self.assertEqual([node["label"] for node in graph["nodes"]], ["ref", "bbb", "aaa"])
        self.assertEqual(graph["candidate_count"], 3)
        self.assertEqual(graph["shown_count"], 2)

    def test_rank_by_count_and_similarity_change_selected_variants(self):
        rows = pd.DataFrame({
            "hypothesis_word": ["oft", "oft", "oft", "nah", "rar"],
            "similarity": [0.1, 0.1, 0.1, 0.9, 0.5],
        })
        tfidf = {"rar": 0.9, "nah": 0.5, "oft": 0.1}

        def labels(rank_by):
            graph = build_levenshtein_ring_graph(rows, "ref", top_n=1, rank_by=rank_by,
                                                 tfidf_by_hypothesis=tfidf)
            self.assertEqual(graph["rank_by"], rank_by)
            return [node["label"] for node in graph["nodes"][1:]]

        self.assertEqual(labels("tfidf"), ["rar"])
        self.assertEqual(labels("count"), ["oft"])
        self.assertEqual(labels("similarity"), ["nah"])

    def test_rejects_unknown_rank_by(self):
        rows = pd.DataFrame({"hypothesis_word": ["a"], "similarity": [0.5]})

        with self.assertRaises(ValueError):
            build_levenshtein_ring_graph(rows, "ref", rank_by="random")

    def test_max_edge_distance_drops_distant_pairs(self):
        rows = pd.DataFrame({
            "hypothesis_word": ["nid", "nit", "nüt", "gar nüt"],
            "similarity": [0.5, 0.5, 0.5, 0.5],
        })

        graph = build_levenshtein_ring_graph(rows, "nicht", max_edge_distance=1)

        self.assertEqual(len(graph["nodes"]), 5)
        self.assertTrue(all(edge["distance"] <= 1 for edge in graph["edges"]))
        self.assertEqual(graph["max_edge_distance"], 1)

    def test_wrap_label_splits_long_words_evenly_without_losing_characters(self):
        self.assertEqual(wrap_label("nicht"), ["nicht"])
        self.assertEqual(wrap_label("abcdefgh"), ["abcdefgh"])
        self.assertEqual(wrap_label("abcdefghi"), ["abcde", "fghi"])

        word = "arbeitsnehmerinteressentenvertretungen"
        lines = wrap_label(word)
        self.assertEqual("".join(lines), word)
        self.assertTrue(all(len(line) <= 8 for line in lines))

    def test_wrap_label_handles_empty_word_and_rejects_invalid_width(self):
        self.assertEqual(wrap_label(""), [""])
        with self.assertRaises(ValueError):
            wrap_label("wort", max_chars=0)

    def test_nodes_carry_wrapped_label_lines(self):
        rows = pd.DataFrame({"hypothesis_word": ["bundesversammlung"], "similarity": [0.5]})

        graph = build_levenshtein_ring_graph(rows, "ref")

        self.assertEqual(graph["nodes"][0]["label_lines"], ["ref"])
        self.assertEqual("".join(graph["nodes"][1]["label_lines"]), "bundesversammlung")

    def test_default_edge_threshold_is_median_for_small_graphs(self):
        self.assertEqual(default_edge_threshold([1, 2, 3, 4, 5]), 3)
        self.assertEqual(default_edge_threshold([]), 1)

    def test_default_edge_threshold_caps_visible_edges_for_large_graphs(self):
        distances = [1] * 100 + [2] * 100 + [3] * 100

        threshold = default_edge_threshold(distances, max_visible_edges=150)

        self.assertEqual(threshold, 1)
        self.assertLessEqual(sum(d <= threshold for d in distances), 150)

    def test_default_edge_threshold_keeps_smallest_distance_visible(self):
        self.assertEqual(default_edge_threshold([4] * 200, max_visible_edges=150), 4)

    def test_default_edge_distance_by_count_only_uses_edges_of_shown_variants(self):
        rows = pd.DataFrame({
            "hypothesis_word": ["aaaa", "aaab", "bbbb"],
            "similarity": [0.5, 0.5, 0.5],
        })

        graph = build_levenshtein_ring_graph(rows, "ref", rank_by="similarity")

        self.assertEqual([node["label"] for node in graph["nodes"][1:]], ["aaaa", "aaab", "bbbb"])
        # Distances: aaaa-aaab = 1, aaaa-bbbb = 4, aaab-bbbb = 3.
        self.assertEqual(graph["default_edge_distance_by_count"], [1, 1, 1, 3])

    def test_empty_candidates_returns_reference_only(self):
        rows = pd.DataFrame({
            "hypothesis_word": [None, "ref"],
            "similarity": [0.2, 1.0],
        })

        graph = build_levenshtein_ring_graph(rows, "ref")

        self.assertEqual(graph["candidate_count"], 0)
        self.assertEqual(graph["default_edge_distance_by_count"], [1])
        self.assertEqual(len(graph["nodes"]), 1)
        self.assertEqual(graph["nodes"][0]["label_lines"], ["ref"])
        self.assertEqual(graph["edges"], [])


if __name__ == "__main__":
    unittest.main()
