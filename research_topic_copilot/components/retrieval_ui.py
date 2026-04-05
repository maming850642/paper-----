from __future__ import annotations

import pandas as pd
import streamlit as st

from research_topic_copilot.components.charts import create_source_distribution_pie
from research_topic_copilot.graph_runner import GraphRunner


def render_retrieval(runner: GraphRunner) -> str:
    state = runner.get_state()
    literature_set = state.get("literature_set")

    if literature_set is None:
        user_input = st.text_area(
            "请描述您的研究兴趣",
            height=100,
            placeholder="例如：我对大模型在医疗诊断中的应用很感兴趣...",
        )
        if st.button("开始检索", type="primary"):
            runner.run_retrieval(user_input)
            return "search"
        return ""

    keywords = literature_set.search_keywords or []
    st.markdown("检索关键词: " + " | ".join([f"`{kw}`" for kw in keywords]))

    if literature_set.total_count == 0:
        st.warning("未检索到相关文献，请调整关键词")
    else:
        papers = literature_set.papers or []
        rows = []
        for idx, paper in enumerate(papers, start=1):
            row = {
                "序号": idx,
                "标题": paper.title,
                "年份": paper.year,
                "来源": paper.source,
                "级别": paper.source_tier.value if paper.source_tier else "",
                "作者": ", ".join(paper.authors) if paper.authors else "",
            }
            if paper.doi:
                row["DOI"] = paper.doi
            rows.append(row)

        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True)

        # DOI 可点击链接
        doi_papers = [p for p in papers if p.doi]
        if doi_papers:
            with st.expander("DOI 链接"):
                for p in doi_papers:
                    st.markdown(f"- [{p.title[:60]}{'...' if len(p.title) > 60 else ''}](https://doi.org/{p.doi})")

        source_dist = literature_set.source_distribution
        if source_dist:
            fig = create_source_distribution_pie(source_dist)
            st.plotly_chart(fig, use_container_width=True)

    cols = st.columns(2)
    if cols[0].button("继续到分析", type="primary"):
        return "next"
    if cols[1].button("调整重试"):
        runner.rollback_to("input")
        return "retry"

    return ""
