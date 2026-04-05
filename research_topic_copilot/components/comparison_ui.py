from __future__ import annotations

import streamlit as st
import pandas as pd

from research_topic_copilot.components.charts import create_comparison_bar_chart


def render_comparison(runner) -> str:
    state = runner.get_state()
    matrix = state.get("comparison_matrix")
    stage = state.get("current_stage", "")

    if "failed" in stage:
        st.error("比较失败，请重试")
        cols = st.columns(2)
        if cols[0].button("重新比较", type="primary"):
            return "retry"
        if cols[1].button("回溯到分析阶段"):
            return "back_to_analysis"
        return ""

    if matrix is None:
        st.info("等待比较数据...")
        return ""

    st.subheader(f"候选路径比较 ({len(matrix.paths)} 条)")

    fig = create_comparison_bar_chart(matrix)
    st.plotly_chart(fig, use_container_width=True)

    if matrix.dimensions_explained:
        lines = [f"**{k}**: {v}" for k, v in matrix.dimensions_explained.items()]
        st.info("\n".join(lines))

    rows = []
    for path in matrix.paths:
        rows.append({
            "路径": path.title,
            "创新性": path.scores.get("innovation", 0.0),
            "可行性": path.scores.get("feasibility", 0.0),
            "影响力": path.scores.get("impact", 0.0),
            "优势": ", ".join(path.strengths),
            "劣势": ", ".join(path.weaknesses),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True)

    for path in matrix.paths:
        with st.expander(path.title):
            st.write(path.description)
            if path.evidence:
                st.write("**支撑文献**:")
                for ref in path.evidence:
                    st.write(f"- {ref.title} ({ref.year}) - {ref.authors[0] if ref.authors else 'Unknown'}")
            if path.strengths:
                st.write("**优势**:")
                for s in path.strengths:
                    st.write(f"- {s}")
            if path.weaknesses:
                st.write("**劣势**:")
                for w in path.weaknesses:
                    st.write(f"- {w}")

    lit_set = state.get("literature_set")
    if lit_set and hasattr(lit_set, "total_count"):
        st.caption(f"共分析 {lit_set.total_count} 篇文献")

    cols = st.columns(2)
    if cols[0].button("继续到收敛", type="primary"):
        return "next"
    if cols[1].button("重新比较"):
        return "retry"

    return ""
