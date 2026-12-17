"""Free-text search over whole corpus sentences, for the Corpus Explorer (DIAL-36).

One row per sentence with its reference and both transcripts. The case-insensitive substring match is shared with
the Occurrences filter (`occurrence_table.filter_occurrences`), so both search the same way.
"""

import re
from collections.abc import Collection, Mapping

import pandas as pd

# The sentence texts the Explorer searches, in the order they are offered.
SENTENCE_TEXT_COLUMNS = ("reference", "dit_hypothesis", "dat_hypothesis")
MODELS_DIFFER_COLUMN = "models_differ"
_SEARCH_PREFIX = "search_"


def contains_mask(texts: pd.DataFrame, search: str, casefolded: bool = False) -> pd.Series:
    """True for the rows where any column of `texts` contains `search`, ignoring case; all True for a blank search.

    `casefolded=True` skips lowercasing for columns that already are (see `build_sentence_table`), which is most
    of the cost on a whole corpus.
    """
    needle = search.strip().casefold()
    if not needle:
        return pd.Series(True, index=texts.index)
    if not casefolded:
        texts = texts.fillna("").astype(str).apply(lambda column: column.str.casefold())
    return texts.apply(lambda column: column.str.contains(needle, regex=False)).any(axis=1)


def normalize_transcript(texts: pd.Series) -> pd.Series:
    """Transcripts reduced to lowercase words without punctuation, to compare two models' transcripts.

    A cheap, vectorised take on `preprocessing.tokenize`: the same lowercasing, ß and % rules and character set,
    but without spelling numbers out as digits, which would take minutes on a whole corpus.
    """
    return (
        texts.fillna("").astype(str).str.lower()
        .str.replace("ß", "ss", regex=False)
        .str.replace("%", " prozent ", regex=False)
        .str.replace(r"[^a-z0-9äöü\s]", "", regex=True)
        .str.split().str.join(" ")
    )


def build_sentence_table(sentences: pd.DataFrame) -> pd.DataFrame:
    """The sentence table prepared for searching: a lowercased copy of each text column and whether DIT and DAT
    wrote different words (`MODELS_DIFFER_COLUMN`). Built once per corpus selection, so each search only matches."""
    prepared = {
        f"{_SEARCH_PREFIX}{column}": sentences[column].fillna("").astype(str).str.casefold()
        for column in SENTENCE_TEXT_COLUMNS
    }
    prepared[MODELS_DIFFER_COLUMN] = (
        normalize_transcript(sentences["dit_hypothesis"]) != normalize_transcript(sentences["dat_hypothesis"])
    )
    return sentences.assign(**prepared)


def filter_sentences(table: pd.DataFrame, search: str = "", search_in: Collection[str] = SENTENCE_TEXT_COLUMNS,
                     filters: Mapping[str, Collection[str]] | None = None,
                     models_differ_only: bool = False) -> pd.DataFrame:
    """Rows of a `build_sentence_table` table matching every given filter; empty filters keep everything.

    `search` is a case-insensitive substring of any of the `search_in` texts. `filters` maps a column to the values
    to keep, e.g. {"dialect_region": ["Bern"]}; an empty value list keeps every row.
    """
    unknown = set(search_in) - set(SENTENCE_TEXT_COLUMNS)
    if unknown:
        raise ValueError(f"search_in must be among {SENTENCE_TEXT_COLUMNS}; got {sorted(unknown)}")

    keep = contains_mask(table[[f"{_SEARCH_PREFIX}{c}" for c in search_in]], search, casefolded=True)
    for column, values in (filters or {}).items():
        if values:
            keep &= table[column].isin(values)
    if models_differ_only:
        keep &= table[MODELS_DIFFER_COLUMN]
    return table[keep]


def term_counts(table: pd.DataFrame, search: str) -> dict[str, int]:
    """How often `search` occurs in each text column of a `build_sentence_table` table, ignoring case and counting
    inside words too ("haus" counts once in "Krankenhaus"); all zero for a blank search."""
    needle = search.strip().casefold()
    if not needle:
        return dict.fromkeys(SENTENCE_TEXT_COLUMNS, 0)
    return {column: int(table[f"{_SEARCH_PREFIX}{column}"].str.count(re.escape(needle)).sum())
            for column in SENTENCE_TEXT_COLUMNS}


def region_breakdown(matches: pd.DataFrame, sentences: pd.DataFrame,
                     column: str = "dialect_region") -> pd.DataFrame:
    """Per value of `column` in `sentences`: the number of `matches` (a subset of `sentences`), the number of
    sentences and the matches' share of them in percent, so groups of different sizes can be compared."""
    total = sentences[column].astype(str).value_counts()
    matched = matches[column].astype(str).value_counts().reindex(total.index, fill_value=0)
    return (
        pd.DataFrame({column: total.index, "matches": matched.to_numpy(), "sentences": total.to_numpy()})
        .assign(share=lambda df: (df["matches"] / df["sentences"] * 100).round(1))
        .sort_values(column).reset_index(drop=True)
    )
