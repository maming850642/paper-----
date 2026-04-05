from __future__ import annotations

import streamlit as st

from research_topic_copilot.graph_runner import GraphRunner
from research_topic_copilot.models import (
    STAGE_INPUT,
    STAGE_RETRIEVAL_DONE,
    STAGE_ANALYSIS_DONE,
    STAGE_COMPARISON_DONE,
    STAGE_DONE,
    STAGE_INDEX_MAP,
)

_STAGES = [
    (STAGE_INPUT, "1. 输入"),
    (STAGE_RETRIEVAL_DONE, "2. 文献检索"),
    (STAGE_ANALYSIS_DONE, "3. 方向分析"),
    (STAGE_COMPARISON_DONE, "4. 路径比较"),
    (STAGE_DONE, "5. 选题收敛"),
]


def render_sidebar(runner: GraphRunner) -> str | None:
    st.sidebar.title("科研选题副驾")
    st.sidebar.markdown("输入研究兴趣，系统协助您完成选题决策。")
    st.sidebar.divider()

    current_stage = runner.get_current_stage()
    current_index = STAGE_INDEX_MAP.get(current_stage, 0)

    for i, (stage, label) in enumerate(_STAGES):
        if i < current_index:
            if stage == STAGE_INPUT:
                st.sidebar.markdown(f"{label}")
            else:
                if st.sidebar.button(
                    f"{label} ...", key=stage
                ):
                    return stage
        elif i == current_index:
            st.sidebar.markdown(f"**{label}** ...")
        else:
            st.sidebar.markdown(f"{label}")

    st.sidebar.divider()

    if st.sidebar.button("重新开始"):
        return "reset"

    return None
