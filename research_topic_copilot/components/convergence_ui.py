from __future__ import annotations

import streamlit as st

from research_topic_copilot.components.charts import create_rationale_text
from research_topic_copilot.config import settings


def render_convergence(runner) -> str | None:
    state = runner.get_state()
    recommendations = state.get("recommendations")
    stage = state.get("current_stage", "")

    if "failed" in stage:
        st.error("生成失败，请重试")
        cols = st.columns(2)
        if cols[0].button("重新生成", type="primary"):
            return "retry"
        if cols[1].button("回溯到比较阶段"):
            return "back_to_comparison"
        return None

    if recommendations is None:
        st.info("等待选题建议数据...")
        return None

    for i, rec in enumerate(recommendations, 1):
        st.subheader(f"Top-{i}: {rec.topic_title}")
        st.markdown(f"**研究问题:** {rec.research_question}")
        if rec.confidence_score < settings.min_confidence_threshold:
            st.warning(f"低置信度 {rec.confidence_score:.0%}")
        st.progress(rec.confidence_score, text=f"置信度: {rec.confidence_score:.0%}")

        rationale_text = create_rationale_text(rec.rationale)
        if rationale_text:
            st.markdown(rationale_text)

        if rec.feasibility is not None:
            with st.expander("可行性评估"):
                st.markdown(f"**数据可获得性:** {rec.feasibility.data_availability}")
                st.markdown(f"**方法论基础:** {rec.feasibility.method_basis}")
                if rec.feasibility.risk_factors:
                    st.markdown("**风险因素:**")
                    for risk in rec.feasibility.risk_factors:
                        st.markdown(f"- {risk}")

        if rec.alternative_paths:
            with st.expander("备选路径"):
                for alt in rec.alternative_paths:
                    st.markdown(f"- **{alt.title}**: {alt.brief_reason}")

        st.caption(
            f"分析文献数: {rec.total_papers_analyzed} "
            f"| 生成时间: {rec.generation_timestamp}"
        )
        st.divider()

    cols = st.columns(2)
    if cols[0].button("采纳", type="primary"):
        return "adopt"
    if cols[1].button("重新生成"):
        return "retry"

    return None
