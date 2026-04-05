from __future__ import annotations

import streamlit as st

from research_topic_copilot.models import Hotness


_HOTNESS_LABELS = {
    Hotness.RISING: ":green[Rising]",
    Hotness.STABLE: ":blue[Stable]",
    Hotness.DECLINING: ":red[Declining]",
}


def render_analysis(runner) -> str:
    state = runner.get_state()
    direction_tree = state.get("direction_tree")
    stage = state.get("current_stage", "")
    error_message = state.get("error_message", "")

    if "failed" in stage:
        st.error("方向分析失败")
        if error_message:
            st.exception(Exception(error_message))
        cols = st.columns(2)
        if cols[0].button("重试分析", type="primary"):
            return "retry"
        if cols[1].button("回溯到检索阶段"):
            return "back_to_retrieval"
        return ""

    if direction_tree is None:
        st.info("等待分析数据...")
        return ""

    st.subheader(
        f"方向分析结果 ({direction_tree.total_directions} 个方向, "
        f"覆盖率 {direction_tree.coverage_ratio:.0%})"
    )

    for d in direction_tree.directions:
        hotness_label = _HOTNESS_LABELS.get(d.hotness, "")
        title = f"{d.name} ({d.paper_count}篇) {hotness_label}"
        with st.expander(title):
            if d.sub_directions:
                st.write("**子方向**:")
                for sub in d.sub_directions:
                    st.write(f"- {sub.name} ({sub.paper_count}篇)")
            if d.gap_indicators:
                st.write("**研究空白**:")
                for gap in d.gap_indicators:
                    st.write(f"- {gap}")

    cols = st.columns(2)
    if cols[0].button("继续到比较", type="primary"):
        return "next"
    if cols[1].button("重新分析"):
        return "retry"

    return ""
