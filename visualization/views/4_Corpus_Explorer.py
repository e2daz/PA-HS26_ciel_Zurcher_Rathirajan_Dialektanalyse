"""
Corpus Explorer: free-text search over every sentence of the corpora (DIAL-36).

Built on the Occurrences component of the word analysis, but not tied to one word: the search matches the reference
sentence and both transcripts. Selecting a sentence opens its audio and word alignment in a pop-up.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from views.render_helpers import _corpus_summary as summary, _occurrences as occurrences  # noqa: E402
from _auth import render_audio_gate  # noqa: E402
from _data import corpus_sentences, sentence_alignments  # noqa: E402
from _filters import render_region_filter, shared_filters  # noqa: E402
from _help import chart_help  # noqa: E402
from _layout import sidebar_counts  # noqa: E402
from corpus_search import SENTENCE_TEXT_COLUMNS, filter_sentences  # noqa: E402
from occurrence_table import SHOW_ALL, SHOW_MODELS_DIFFER  # noqa: E402

KEY = "explorer"
# Rows sent to the browser; the counts always cover every match.
MAX_ROWS = 1000
# Bumped when the sentence pop-up is closed: a new table key clears the selection, so the pop-up stays closed.
_TABLE_NONCE_KEY = f"{KEY}_table_nonce"
_DIALOG_CSS = '[data-testid="stDialog"] [role="dialog"] { min-height: 60vh; }'

SEARCH_IN = {
    "All": ("reference", "dit_hypothesis", "dat_hypothesis"),
    "Reference": ("reference",),
    "DIT": ("dit_hypothesis",),
    "DAT": ("dat_hypothesis",),
}
AGE_ORDER = ["teens", "twenties", "thirties", "fourties", "fifties", "sixties", "seventies", "eighties"]

# Also the table's column order; "dataset" is appended when both corpora are shown.
COLUMN_CONFIG = {
    "dialect_region": st.column_config.TextColumn("region"),
    "canton": st.column_config.TextColumn("canton"),
    "reference": st.column_config.TextColumn("reference sentence", width="large"),
    "dit_hypothesis": st.column_config.TextColumn("DIT transcript", width="large",
                                                  help="What Whisper (DIT) transcribed."),
    "dat_hypothesis": st.column_config.TextColumn("DAT transcript", width="large",
                                                  help="What the FHNW model (DAT) transcribed."),
    "gender": st.column_config.TextColumn("gender"),
    "age": st.column_config.TextColumn("age"),
    "dataset": st.column_config.TextColumn("dataset"),
}


def _close_sentence() -> None:
    st.session_state[_TABLE_NONCE_KEY] = st.session_state.get(_TABLE_NONCE_KEY, 0) + 1


@st.dialog("Sentence", width="large", on_dismiss=_close_sentence)
def _sentence_dialog(row: pd.Series, regions: tuple[str, ...], dataset: str) -> None:
    """Audio and word alignment of the selected sentence, the same details as in the Occurrences tab."""
    # The pop-up grows with its content; while it is still loading, that would cut off the second spinner.
    st.html(f"<style>{_DIALOG_CSS}</style>")
    st.markdown(f"#### {occurrences.sentence_header(row)}")
    render_audio_gate()
    with st.spinner("Loading the word alignment…"):
        alignments = sentence_alignments(row["path"], regions, dataset)
    # One sentence at a time, so the technical alignment is shown right away.
    occurrences.render_sentence_details(row, alignments, None, row["dataset"], show_technical=True)


def _values_present(table: pd.DataFrame, column: str, order: list[str] | None = None) -> list[str]:
    """The distinct values of `column`, in `order` if given, else alphabetically."""
    present = set(table[column].dropna())
    return [v for v in order if v in present] if order else sorted(present)


# --- Page 4 ---
dataset, include_preterite = shared_filters()
regions = tuple(render_region_filter())

with st.spinner("Loading the corpus sentences…"):
    table = corpus_sentences(dataset, regions, include_preterite)
sidebar_counts(sentences=len(table))

st.title("Corpus Explorer")
st.caption("Search every sentence of the corpora: the reference and what Whisper (DIT) and the FHNW model (DAT) "
           "transcribed. Select a sentence to listen to it and see its word alignment.")

controls, summary_column = st.columns(2, gap="medium")
search = occurrences.search_input(
    controls, KEY,
    help="Case-insensitive; finds the text anywhere in the chosen sentences, also inside words "
         "(haus also finds Krankenhaus). Leave empty to see every sentence.",
)
col_search_in, col_show = controls.columns(2)
search_in = col_search_in.radio("Search in", options=list(SEARCH_IN), horizontal=True, key=f"{KEY}_search_in",
                                persist_state="session",
                                help="Which sentences the search looks at: the reference, a transcript, or all three.")
show = occurrences.show_radio(col_show, KEY, [SHOW_ALL, SHOW_MODELS_DIFFER],
                              help="All sentences, or only those where DIT and DAT wrote different words "
                                   "(ignoring case and punctuation).")
col_canton, col_gender, col_age = controls.columns(3)
cantons = col_canton.multiselect("Canton", _values_present(table, "canton"), key=f"{KEY}_canton",
                                 persist_state="session", placeholder="All")
genders = col_gender.multiselect("Gender", _values_present(table, "gender"), key=f"{KEY}_gender",
                                 persist_state="session", placeholder="All",
                                 help="SDS-200 has no gender for some speakers; those drop out when filtering.")
ages = col_age.multiselect("Age", _values_present(table, "age", AGE_ORDER), key=f"{KEY}_age",
                           persist_state="session", placeholder="All",
                           help="SDS-200 has no age for some speakers; those drop out when filtering.")

metadata_filters = {"canton": cantons, "gender": genders, "age": ages}
filtered = filter_sentences(table, search, search_in=SEARCH_IN[search_in], filters=metadata_filters,
                            models_differ_only=show == SHOW_MODELS_DIFFER)
with summary_column:
    # The search-text counts compare all three texts, whichever one the search is limited to.
    in_any_text = (filter_sentences(table, search, filters=metadata_filters,
                                    models_differ_only=show == SHOW_MODELS_DIFFER)
                   if search.strip() and SEARCH_IN[search_in] != SENTENCE_TEXT_COLUMNS else filtered)
    summary.render_hit_summary(filtered, table, search, in_any_text)

row = occurrences.selectable_table(
    filtered, len(table), key=KEY, column_config=COLUMN_CONFIG,
    # The sidebar filters are part of the state too: they change which row a selection points at.
    filter_state=(dataset, regions, include_preterite, search, search_in, show, tuple(cantons), tuple(genders),
                  tuple(ages), st.session_state.get(_TABLE_NONCE_KEY, 0)),
    noun="sentences", show_dataset=table["dataset"].nunique() > 1, max_rows=MAX_ROWS,
)
chart_help(
    "Every sentence of the selected corpora that matches the search and filters, with the reference and both "
    "transcripts. Up to 1,000 sentences are listed; the count above the table covers all of them.",
    "Search or filter above the table and click a column header to sort. Select a row to listen to the sentence "
    "and see its word alignment; close the pop-up to get back to the table.",
)

if row is not None:
    _sentence_dialog(row, regions, dataset)
