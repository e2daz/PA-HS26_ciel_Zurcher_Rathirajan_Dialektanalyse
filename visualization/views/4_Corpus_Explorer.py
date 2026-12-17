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
from i18n import localized, number, t  # noqa: E402

KEY = "explorer"
# Rows sent to the browser; the counts always cover every match.
MAX_ROWS = 1000
# Bumped when the sentence pop-up is closed: a new table key clears the selection, so the pop-up stays closed.
_TABLE_NONCE_KEY = f"{KEY}_table_nonce"
_DIALOG_CSS = '[data-testid="stDialog"] [role="dialog"] { min-height: 60vh; }'

# Which sentences the search looks at; the labels are `explorer.search_in_<option>`.
SEARCH_IN = {
    "all": ("reference", "dit_hypothesis", "dat_hypothesis"),
    "reference": ("reference",),
    "dit": ("dit_hypothesis",),
    "dat": ("dat_hypothesis",),
}
AGE_ORDER = ["teens", "twenties", "thirties", "fourties", "fifties", "sixties", "seventies", "eighties"]

def _columns() -> dict:
    """Columns of the sentence table, also its order; "dataset" is appended when both corpora are shown."""
    return {
        "dialect_region": st.column_config.TextColumn(t("occurrences.col_region")),
        "canton": st.column_config.TextColumn(t("explorer.col_canton")),
        "reference": st.column_config.TextColumn(t("occurrences.col_reference_sentence"), width="large"),
        "dit_hypothesis": st.column_config.TextColumn(t("occurrences.col_dit_transcript"), width="large",
                                                      help=t("explorer.col_dit_help")),
        "dat_hypothesis": st.column_config.TextColumn(t("occurrences.col_dat_transcript"), width="large",
                                                      help=t("explorer.col_dat_help")),
        "gender": st.column_config.TextColumn(t("explorer.col_gender")),
        "age": st.column_config.TextColumn(t("explorer.col_age")),
        "dataset": st.column_config.TextColumn(t("occurrences.col_dataset")),
    }


def _close_sentence() -> None:
    st.session_state[_TABLE_NONCE_KEY] = st.session_state.get(_TABLE_NONCE_KEY, 0) + 1


@st.dialog(t("explorer.sentence"), width="large", on_dismiss=_close_sentence)
def _sentence_dialog(row: pd.Series, regions: tuple[str, ...], dataset: str) -> None:
    """Audio and word alignment of the selected sentence, the same details as in the Occurrences tab."""
    # The pop-up grows with its content; while it is still loading, that would cut off the second spinner.
    st.html(f"<style>{_DIALOG_CSS}</style>")
    st.markdown(f"#### {occurrences.sentence_header(row)}")
    render_audio_gate()
    with st.spinner(t("explorer.loading_alignment")):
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

with st.spinner(t("explorer.loading_sentences")):
    table = corpus_sentences(dataset, regions, include_preterite)
sidebar_counts(t("counts.sentences", n=number(len(table))))

st.title(t("nav.corpus_explorer"))
st.caption(t("explorer.intro"))

controls, summary_column = st.columns(2, gap="medium")
search = occurrences.search_input(
    controls, KEY,
    help=t("explorer.search_help"),
)
col_search_in, col_show = controls.columns(2)
search_in = col_search_in.radio(t("explorer.search_in"), options=list(SEARCH_IN),
                                format_func=lambda option: t(f"explorer.search_in_{option}"), horizontal=True,
                                key=localized(f"{KEY}_search_scope"), persist_state="session",
                                help=t("explorer.search_in_help"))
show = occurrences.show_radio(col_show, KEY, [SHOW_ALL, SHOW_MODELS_DIFFER],
                              help=t("explorer.show_help"))
col_canton, col_gender, col_age = controls.columns(3)
cantons = col_canton.multiselect(t("explorer.canton"), _values_present(table, "canton"), key=f"{KEY}_canton",
                                 persist_state="session", placeholder=t("occurrences.all"))
genders = col_gender.multiselect(t("explorer.gender"), _values_present(table, "gender"), key=f"{KEY}_gender",
                                 persist_state="session", placeholder=t("occurrences.all"),
                                 help=t("explorer.gender_help"))
ages = col_age.multiselect(t("explorer.age"), _values_present(table, "age", AGE_ORDER), key=f"{KEY}_age",
                           persist_state="session", placeholder=t("occurrences.all"), help=t("explorer.age_help"))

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
    filtered, len(table), key=KEY, column_config=_columns(),
    # The sidebar filters are part of the state too: they change which row a selection points at.
    filter_state=(dataset, regions, include_preterite, search, search_in, show, tuple(cantons), tuple(genders),
                  tuple(ages), st.session_state.get(_TABLE_NONCE_KEY, 0)),
    count_key="explorer.count", show_dataset=table["dataset"].nunique() > 1, max_rows=MAX_ROWS,
)
chart_help(t("explorer.table_shows", n=number(MAX_ROWS)), t("explorer.table_use"))

if row is not None:
    _sentence_dialog(row, regions, dataset)
