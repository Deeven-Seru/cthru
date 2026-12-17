"""Research Page for C-THRU.

Features:
- Table of papers loaded strictly from data/papers_table.json
- Built from references/references.bib, references/*.pdf, references/links.txt
- Author summary notice: "Summaries are the author's own; verify against the paper."
- If 0 entries: shows "Papers not loaded" and nothing else
- Notice if paper count differs from expected_papers (15)
- Searchable & sortable dataframe
"""

import json
import pandas as pd
import streamlit as st

from cthru.app_theme import load_site_config, render_breadcrumb, render_footer
from cthru.paths import resolve_path


def load_papers_data() -> list:
    p = resolve_path("data/papers_table.json")
    if not p.exists():
        return []
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def show_research():
    st.markdown(render_breadcrumb("Research"), unsafe_allow_html=True)
    st.markdown("## 📚 Literature & Research Benchmarks")
    conf = load_site_config()
    expected_papers = conf.get("project", {}).get("expected_papers", 15)

    papers = load_papers_data()
    found_count = len(papers)

    # Rule: If references/ has no entries, show "Papers not loaded" and nothing else.
    if found_count == 0:
        st.warning("Papers not loaded")
        st.caption(f"Expected {expected_papers}, found {found_count}. Add references/*.pdf and references/references.bib, then run scripts/build_papers_table.py.")
        st.markdown(render_footer(), unsafe_allow_html=True)
        return

    with st.container(border=True):
        st.info("ℹ️ *Summaries are the author's own; verify against the paper.*")

        if found_count != expected_papers:
            st.warning(f"Expected {expected_papers}, found {found_count}")

        st.markdown(f"**Loaded Papers**: `{found_count}` / `{expected_papers}` expected")

        search_query = st.text_input("🔍 Search literature (title, venue, method, dataset)", value="", placeholder="Filter papers...")

        df = pd.DataFrame(papers)
        if search_query:
            mask = (
                df["title"].str.contains(search_query, case=False, na=False)
                | df["venue"].str.contains(search_query, case=False, na=False)
                | df["method"].str.contains(search_query, case=False, na=False)
                | df["data"].str.contains(search_query, case=False, na=False)
            )
            filtered_df = df[mask]
        else:
            filtered_df = df

        st.dataframe(
            filtered_df,
            column_config={
                "link": st.column_config.LinkColumn("Paper Link", display_text="Publisher Link"),
                "title": st.column_config.TextColumn("Title", width="medium"),
                "year": st.column_config.TextColumn("Year", width="small"),
                "venue": st.column_config.TextColumn("Venue", width="small"),
                "method": st.column_config.TextColumn("Method", width="medium"),
                "data": st.column_config.TextColumn("Data", width="medium"),
                "reported_metrics": st.column_config.TextColumn("Reported Metrics", width="medium"),
                "limitation": st.column_config.TextColumn("Limitation", width="medium"),
                "how_cthru_relates": st.column_config.TextColumn("How C-THRU Relates", width="medium"),
            },
            width="stretch",
            hide_index=True,
        )

    st.markdown(render_footer(), unsafe_allow_html=True)


if __name__ == "__main__":
    show_research()
