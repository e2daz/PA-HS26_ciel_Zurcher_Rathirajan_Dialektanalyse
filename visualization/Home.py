"""
Swiss German Dialect Analysis: entry script. Sets up navigation and the filters shared by all pages.

Run: streamlit run visualization/Home.py
"""
import streamlit as st

import _filters
from i18n import render_language_selector, t

st.set_page_config(page_title=t("app.page_title"), layout="wide")

# Streamlit reserves an empty header row above the page and 10rem below it. Instead, the header becomes
# see-through (only its buttons take clicks), so the analysis tabs sit in that row and stay there while
# scrolling, and a page without more content ends where its content ends.
# The sticky tab bar needs an opaque background so content scrolls behind it, in the app's theme colour.
tab_bar_background = "#0e1117" if st.context.theme.type == "dark" else "#ffffff"
st.markdown(f"""<style>
[data-testid='stMainBlockContainer'] {{ padding-top: 0.75rem; padding-bottom: 2rem; }}
[data-testid='stHeader'] {{ background: transparent; }}
[data-testid='stHeader'], [data-testid='stHeader'] * {{ pointer-events: none !important; }}
[data-testid='stHeader'] button, [data-testid='stHeader'] button *, [data-testid='stHeader'] a {{
  pointer-events: auto !important;
}}
/* Blocks that only carry CSS would still take a row gap each, pushing the page down. */
[data-testid='stElementContainer']:has(> [data-testid='stMarkdown'] [data-testid='stMarkdownContainer'] > style:only-child),
[data-testid='stElementContainer']:has(> [data-testid='stHtml'] > style:only-child) {{ display: none; }}
.stTabs [role='tablist'] {{
  position: sticky; top: 18px; z-index: 100; background: {tab_bar_background};
}}
</style>""", unsafe_allow_html=True)

# The page files live in views/, not pages/: Streamlit treats a pages/ folder next to the entry script as old-style
# pages. If the first request after a server start was a page URL such as /Corpus_Explorer, it then ran that file
# without this script, so the shared filters were missing and the page crashed (DIAL-40).
about = st.Page("views/3_About.py", title=t("nav.about"))
# The pages are listed above the filters in the sidebar, so the top of the page is free for the analysis tabs.
page = st.navigation([
    st.Page("views/1_Dialect_Word_Analysis.py", title=t("nav.word_analysis"), default=True),
    st.Page("views/4_Corpus_Explorer.py", title=t("nav.corpus_explorer")),
    st.Page("views/2_Regional_Distance.py", title=t("nav.regional_distance")),
    about,
], position="sidebar")

# On every page, About included, so the language can be switched anywhere.
render_language_selector()

if page.title != about.title:
    # The word search goes first in the sidebar; the analysis page fills this slot after the filters exist.
    _filters.reserve_word_slot()
    _filters.render_shared_filters()

page.run()
