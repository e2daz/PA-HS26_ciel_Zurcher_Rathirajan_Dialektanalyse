"""One row per occurrence of a searched word, with what the other transcripts have there (DIAL-29, DIAL-38).

The searched word is either a reference word (one occurrence = one reference token, paired with what DIT and DAT
made of it) or a DAT word (one occurrence = one DAT token, paired with the DIT word aligned to it and the reference
word it was written for).
"""

from collections.abc import Collection
from typing import Literal, NamedTuple

import pandas as pd

from corpus_search import contains_mask

DIT_MODEL = "dialect-ignorant"
DAT_MODEL = "dialect-aware"
DAT_DIT_MODEL = "dat-dit"
DELETION_LABEL = "(deleted)"
INSERTION_LABEL = "(inserted)"

EXACT_MATCH = "exact match"
VARIANT = "variant"
DELETION = "deletion"
INSERTION = "insertion"

Anchor = Literal["reference", "dat"]

# An occurrence is one token of the searched word: a sentence (path) and the word's position in its transcript.
# A DAT token's position is `dat_index` (see `_data.word_alignments`).
_OCCURRENCE_KEYS: dict[str, list[str]] = {
    "reference": ["dataset", "path", "reference_index"],
    "dat": ["dataset", "path", "dat_index"],
}
_SENTENCE_COLUMNS = ["dialect_region", "gender", "age", "reference", "dit_hypothesis", "dat_hypothesis"]

SHOW_ALL = "all"
SHOW_DIT_DIFFERS = "dit_differs"  # DIT and the reference have different words at the occurrence
SHOW_MODELS_DIFFER = "models_differ"  # DIT and DAT transcribed the occurrence differently


class _Side(NamedTuple):
    """One transcript paired with the searched word: which alignment holds it, in which column, and what an
    occurrence without a word on that side counts as."""
    prefix: str  # "ref", "dit" or "dat": the table columns are <prefix>_word, <prefix>_result, <prefix>_similarity
    model: str
    column: str
    missing: str
    missing_label: str


_SIDES: dict[str, tuple[str, list[_Side]]] = {
    # A reference word: DIT and DAT are the hypothesis of REF -> DIT and REF -> DAT.
    "reference": ("ref_word", [
        _Side("dit", DIT_MODEL, "hypothesis_word", DELETION, DELETION_LABEL),
        _Side("dat", DAT_MODEL, "hypothesis_word", DELETION, DELETION_LABEL),
    ]),
    # A DAT word: DIT is the hypothesis of DAT -> DIT (no DIT word = DIT dropped it, shown like a deletion), the
    # reference is the source of REF -> DAT (no reference word = DAT wrote a word the reference does not have).
    "dat": ("dat_word", [
        _Side("dit", DAT_DIT_MODEL, "hypothesis_word", DELETION, DELETION_LABEL),
        _Side("ref", DAT_MODEL, "reference_word", INSERTION, INSERTION_LABEL),
    ]),
}


def _result(words: pd.Series, searched_word: str, missing: str) -> pd.Series:
    result = pd.Series(VARIANT, index=words.index)
    result[words == searched_word] = EXACT_MATCH
    result[words.isna()] = missing
    return result


def occurrence_key(anchor: Anchor) -> list[str]:
    """Columns that identify one occurrence of a word searched from `anchor`."""
    if anchor not in _OCCURRENCE_KEYS:
        raise ValueError(f"anchor must be one of {sorted(_OCCURRENCE_KEYS)}; got {anchor!r}")
    return _OCCURRENCE_KEYS[anchor]


def build_occurrence_table(word_rows: pd.DataFrame, word: str, anchor: Anchor = "reference") -> pd.DataFrame:
    """Pair each occurrence's alignments and attach its sentence metadata.

    anchor="reference": `word_rows` holds the REF -> DIT and REF -> DAT alignments of reference word `word`.
    Returns one row per (dataset, path, reference_index) with `dit_word`/`dat_word` (deletions as
    `DELETION_LABEL`), `dit_result`/`dat_result` (exact match / variant / deletion) and both similarities.

    anchor="dat": `word_rows` holds the REF -> DAT and DAT -> DIT alignments of DAT word `word`, with `dat_index`.
    Returns one row per (dataset, path, dat_index) with `dit_word` (no DIT word as `DELETION_LABEL`) and `ref_word`
    (no reference word as `INSERTION_LABEL`), `dit_result`/`ref_result` and both similarities.

    Either way the table has `ref_word`, `dit_word` and `dat_word` (the searched word fills its own column) and
    the sentence columns that are present.
    """
    key = occurrence_key(anchor)
    own_column, sides = _SIDES[anchor]

    def model_side(side: _Side) -> pd.DataFrame:
        rows = word_rows[word_rows["model"] == side.model][key + [side.column, "similarity"]]
        rows = rows.assign(**{f"{side.prefix}_result": _result(rows[side.column], word, side.missing)})
        return rows.rename(columns={side.column: f"{side.prefix}_word", "similarity": f"{side.prefix}_similarity"})

    rows = word_rows.assign(dataset=word_rows["dataset"].astype(str))
    first, second = sides
    occurrences = model_side(first).merge(model_side(second), on=key, how="outer") if not word_rows.empty \
        else pd.DataFrame(columns=key)
    occurrences = occurrences.assign(dataset=occurrences["dataset"].astype(str))

    sentence_columns = [c for c in _SENTENCE_COLUMNS if c in rows.columns]
    sentences = rows.drop_duplicates(["dataset", "path"])[["dataset", "path"] + sentence_columns]
    table = occurrences.merge(sentences, on=["dataset", "path"], how="left")
    if "dialect_region" in table:
        table["dialect_region"] = table["dialect_region"].astype(str)

    for side in sides:
        word_column = f"{side.prefix}_word"
        if word_column in table:
            table[word_column] = table[word_column].fillna(side.missing_label)
    table[own_column] = word
    return table.sort_values(key).reset_index(drop=True)


def filter_occurrences(table: pd.DataFrame, search: str = "", dit_words: Collection[str] = (),
                       dat_words: Collection[str] = (), regions: Collection[str] = (),
                       show: str = SHOW_ALL, ref_words: Collection[str] = ()) -> pd.DataFrame:
    """Rows of `table` matching every given filter; empty filters keep everything.

    `search` is a case-insensitive substring of the reference sentence, either transcript or any of the three
    words of the occurrence.
    """
    searched = [c for c in ("reference", "dit_hypothesis", "dat_hypothesis", "ref_word", "dit_word", "dat_word")
                if c in table]
    keep = contains_mask(table[searched], search)
    if ref_words:
        keep &= table["ref_word"].isin(ref_words)
    if dit_words:
        keep &= table["dit_word"].isin(dit_words)
    if dat_words:
        keep &= table["dat_word"].isin(dat_words)
    if regions:
        keep &= table["dialect_region"].isin(regions)
    if show == SHOW_DIT_DIFFERS:
        keep &= _words_differ(table["dit_word"], table["ref_word"])
    elif show == SHOW_MODELS_DIFFER:
        keep &= _words_differ(table["dit_word"], table["dat_word"])
    elif show != SHOW_ALL:
        raise ValueError(f"Unknown show filter: {show}")
    return table[keep]


def _words_differ(left: pd.Series, right: pd.Series) -> pd.Series:
    """True where the two sides have different words. No word on either side is the same, whatever label it got:
    in a DAT-anchored row a missing DIT word reads "(deleted)" and a missing reference word "(inserted)"."""
    missing = [DELETION_LABEL, INSERTION_LABEL]
    return (left != right) & ~(left.isin(missing) & right.isin(missing))


def words_by_frequency(table: pd.DataFrame, column: str) -> list[str]:
    """Distinct values of `column`, most frequent first (ties alphabetically), for filter options."""
    counts = table[column].value_counts()
    return sorted(counts.index, key=lambda word: (-counts[word], word))
