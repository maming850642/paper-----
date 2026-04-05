from __future__ import annotations

import sys
from pathlib import Path

# 确保项目根目录 (paper/) 在 sys.path 中
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from research_topic_copilot.graph_runner import GraphRunner
from research_topic_copilot.models import (
    STAGE_INPUT,
    STAGE_RETRIEVAL_DONE,
    STAGE_ANALYSIS_DONE,
    STAGE_COMPARISON_DONE,
    STAGE_DONE,
    STAGE_ORDER,
    STAGE_INDEX_MAP,
    STAGE_DISPLAY,
)
from research_topic_copilot.events import EventBus
from research_topic_copilot.components.sidebar import render_sidebar
from research_topic_copilot.components.retrieval_ui import render_retrieval
from research_topic_copilot.components.analysis_ui import render_analysis
from research_topic_copilot.components.comparison_ui import render_comparison
from research_topic_copilot.components.convergence_ui import render_convergence
from research_topic_copilot.components.reasoning_panel import render_reasoning_panel

st.set_page_config(page_title="科研选题副驾", page_icon=":microscope:", layout="wide")

# ---- 调试信息：显示当前配置 ----
from research_topic_copilot.config import settings
from research_topic_copilot.llm import get_llm
_key = settings.openai_api_key
_masked_key = (_key[:4] + "****" + _key[-4:]) if len(_key) > 8 else "****"
st.sidebar.markdown("---")
st.sidebar.markdown("### 调试信息")
st.sidebar.markdown(f"- **API_BASE**: `{settings.openai_api_base}`")
st.sidebar.markdown(f"- **MODEL**: `{settings.openai_model_name}`")
st.sidebar.markdown(f"- **API_KEY**: `{_masked_key}`")
st.sidebar.markdown(f"- **Temperature**: `{settings.temperature}`")
st.sidebar.markdown(f"- **Max Tokens**: `{settings.max_tokens}`")
st.sidebar.markdown(f"- **Timeout**: `{settings.openai_timeout}s")
try:
    llm = get_llm()
    st.sidebar.markdown(f"- **LLM对象**: `{type(llm).__name__}`")
    st.sidebar.markdown(f"- **实际model**: `{llm.model_name}`")
    st.sidebar.markdown(f"- **实际base_url**: `{llm.openai_api_base}`")
except Exception as e:
    st.sidebar.markdown(f"- **LLM初始化失败**: `{e}`")
# ---- 调试信息结束 ----

if "runner" not in st.session_state:
    st.session_state["runner"] = GraphRunner()
if "event_bus" not in st.session_state:
    st.session_state["event_bus"] = EventBus()

st.session_state["runner"].set_event_bus(st.session_state["event_bus"])


def _generate_markdown_export(state: dict, recs: list) -> str:
    lines = ["# 科研选题建议\n"]
    lines.append(f"用户输入: {state.get('user_input', '')}\n")
    lit_set = state.get("literature_set")
    if lit_set:
        lines.append(f"分析文献数: {lit_set.total_count}\n")
    for i, rec in enumerate(recs, 1):
        lines.append(f"## Top-{i}: {rec.topic_title}\n")
        confidence_tag = f" [低置信度 {rec.confidence_score:.0%}]" if rec.confidence_score < settings.min_confidence_threshold else ""
        lines.append(f"研究问题: {rec.research_question}{confidence_tag}\n")
        lines.append(f"置信度: {rec.confidence_score:.0%}\n")
        for r in rec.rationale:
            lines.append(
                f"- **论点**: {r.claim}\n"
                f"  **推理**: {r.reasoning}\n"
                f"  **证据数**: {len(r.evidence)}\n"
            )
    return "\n".join(lines)


def _completed_stages(current_stage: str) -> list[str]:
    current_index = STAGE_INDEX_MAP.get(current_stage, 0)
    return STAGE_ORDER[1:current_index]


def _render_folded_stages(runner: GraphRunner) -> None:
    state = runner.get_state()
    current_stage = runner.get_current_stage()
    completed = _completed_stages(current_stage)

    for stage in completed:
        if stage == STAGE_RETRIEVAL_DONE:
            lit_set = state.get("literature_set")
            count = lit_set.total_count if lit_set else 0
            with st.expander(f"文献检索完成 ({count} 篇)", expanded=False):
                st.write(f"共检索到 {count} 篇相关文献")
        elif stage == STAGE_ANALYSIS_DONE:
            tree = state.get("direction_tree")
            n = tree.total_directions if tree else 0
            with st.expander(f"方向分析完成 ({n} 个方向)", expanded=False):
                st.write(f"共识别 {n} 个研究方向")
        elif stage == STAGE_COMPARISON_DONE:
            matrix = state.get("comparison_matrix")
            n = len(matrix.paths) if matrix else 0
            with st.expander(f"路径比较完成 ({n} 条候选路径)", expanded=False):
                st.write(f"共生成 {n} 条候选路径")


def _confirm_rollback(target_stage: str) -> None:
    """使用 session_state 模拟对话框，兼容 Streamlit < 1.33。"""
    st.session_state["_pending_rollback"] = target_stage
    st.rerun()


def _render_rollback_dialog() -> None:
    """渲染回滚确认 UI。"""
    target_stage = st.session_state.get("_pending_rollback")
    if target_stage is None:
        return

    display = STAGE_DISPLAY.get(target_stage, target_stage)
    st.warning(f"回滚到「{display}」阶段将清除之后所有阶段的数据。确认回滚？")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("确认回滚", key=f"confirm_rollback_{target_stage}"):
            st.session_state["runner"].rollback_to(target_stage)
            st.session_state["event_bus"].clear()
            st.session_state.pop("_pending_rollback", None)
            st.rerun()
    with col2:
        if st.button("取消回滚", key=f"cancel_rollback_{target_stage}"):
            st.session_state.pop("_pending_rollback", None)
            st.rerun()


def main() -> None:
    sidebar_action = render_sidebar(st.session_state["runner"])
    if sidebar_action == "reset":
        st.session_state["runner"].reset()
        st.session_state["event_bus"].clear()
        st.rerun()
    elif sidebar_action and sidebar_action not in (STAGE_INPUT,):
        _confirm_rollback(sidebar_action)

    # 渲染回滚确认 UI（如果有待确认的回滚请求）
    _render_rollback_dialog()

    current_stage = st.session_state["runner"].get_current_stage()
    runner = st.session_state["runner"]

    _render_folded_stages(runner)

    if current_stage in (STAGE_INPUT, STAGE_RETRIEVAL_DONE):
        action = render_retrieval(runner)
        if action == "search":
            st.rerun()
        elif action == "next":
            with st.status("正在分析研究方向...", expanded=True) as status:
                runner.run_analysis()
                status.update(label="分析完成", state="complete")
            st.rerun()
        elif action == "retry":
            st.rerun()

    elif current_stage in (STAGE_ANALYSIS_DONE, "analysis_failed"):
        action = render_analysis(runner)
        if action == "next":
            with st.status("正在比较候选路径...", expanded=True) as status:
                runner.run_comparison()
                status.update(label="比较完成", state="complete")
            st.rerun()
        elif action == "retry":
            with st.status("正在重新分析...", expanded=True) as status:
                runner.run_analysis()
                status.update(label="分析完成", state="complete")
            st.rerun()
        elif action == "back_to_retrieval":
            runner.rollback_to(STAGE_RETRIEVAL_DONE)
            st.session_state["event_bus"].clear()
            st.rerun()

    elif current_stage in (STAGE_COMPARISON_DONE, "comparison_failed"):
        action = render_comparison(runner)
        if action == "next":
            with st.status("正在生成选题建议...", expanded=True) as status:
                runner.run_convergence()
                status.update(label="生成完成", state="complete")
            st.rerun()
        elif action == "retry":
            with st.status("正在重新比较...", expanded=True) as status:
                runner.run_comparison()
                status.update(label="比较完成", state="complete")
            st.rerun()
        elif action == "back_to_analysis":
            runner.rollback_to(STAGE_ANALYSIS_DONE)
            st.session_state["event_bus"].clear()
            st.rerun()

    elif current_stage in (STAGE_DONE, "convergence_failed"):
        action = render_convergence(runner)
        if action == "adopt":
            st.success("选题建议已采纳")
            state = runner.get_state()
            recs = state.get("recommendations", [])
            md_content = _generate_markdown_export(state, recs)
            st.download_button(
                "导出 Markdown",
                md_content,
                file_name="topic_recommendation.md",
                mime="text/markdown",
            )
        elif action == "retry":
            with st.status("正在重新生成...", expanded=True) as status:
                runner.run_convergence()
                status.update(label="生成完成", state="complete")
            st.rerun()
        elif action == "back_to_comparison":
            runner.rollback_to(STAGE_COMPARISON_DONE)
            st.session_state["event_bus"].clear()
            st.rerun()

    render_reasoning_panel(st.session_state.get("event_bus"))


main()
