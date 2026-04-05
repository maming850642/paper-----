from __future__ import annotations

import time

from langchain_core.tools import tool

from research_topic_copilot.events import EventType, get_active_bus
from research_topic_copilot.llm import get_structured_llm, get_llm
from research_topic_copilot.models import ComparisonMatrix, DirectionTree

_COMPARISON_PROMPT = """你是一位研究路径评估专家。请根据以下研究方向树，提取候选研究路径并进行多维度评估。

要求:
1. 从方向树中提取2-5条候选研究路径
2. 每条路径从三个维度评分 (0.0-5.0):
   - innovation: 创新程度
   - feasibility: 实施可行性
   - impact: 潜在学术影响力
3. 为每条路径列出优势和劣势
4. 引用支撑证据文献

方向树:
{direction_tree_text}

请严格以以下JSON格式输出，不要添加任何额外字段：
{{
  "paths": [
    {{
      "title": "路径标题",
      "description": "路径描述",
      "scores": {{"innovation": 4.0, "feasibility": 3.5, "impact": 4.5}},
      "evidence": [{{"title": "文献标题", "authors": ["作者1"], "year": 2024, "source": "arxiv", "source_tier": "A"}}],
      "strengths": ["优势1", "优势2"],
      "weaknesses": ["劣势1"]
    }}
  ],
  "dimensions_explained": {{"innovation": "创新程度", "feasibility": "实施可行性", "impact": "潜在学术影响力"}}
}}"""


def _format_direction_tree(tree: DirectionTree) -> str:
    lines: list[str] = []
    for d in tree.directions:
        sub = ", ".join(s.name for s in d.sub_directions) if d.sub_directions else "无"
        gaps = "; ".join(d.gap_indicators) if d.gap_indicators else "无"
        lines.append(
            f"方向: {d.name} ({d.paper_count}篇, 热度: {d.hotness.value})\n"
            f"  子方向: {sub}\n"
            f"  研究空白: {gaps}"
        )
    return "\n\n".join(lines)


@tool
def score_candidate_path(path_description: str, dimension: str) -> str:
    """Score a candidate research path on a given dimension. Dimensions: innovation, feasibility, impact."""
    bus = get_active_bus()
    if bus:
        bus.emit(EventType.TOOL_START, "comparison", {"tool_name": "score_candidate_path", "input": f"{dimension}: {path_description}"})
    start = time.time()
    prompt = f"请评估以下研究方向在'{dimension}'维度的得分(0.0-5.0)，并给出理由：\n\n{path_description}"
    response = get_llm().invoke(prompt)
    duration = int((time.time() - start) * 1000)
    if bus:
        bus.emit(EventType.TOOL_END, "comparison", {"output": response.content}, duration_ms=duration)
    return response.content


@tool
def assess_topic_feasibility(topic_description: str) -> str:
    """Assess the feasibility of a research topic including data availability and method basis."""
    bus = get_active_bus()
    if bus:
        bus.emit(EventType.TOOL_START, "comparison", {"tool_name": "assess_topic_feasibility", "input": topic_description})
    start = time.time()
    prompt = f"评估以下研究选题的可行性，包括数据可获得性、方法基础和风险因素：\n\n{topic_description}"
    response = get_llm().invoke(prompt)
    duration = int((time.time() - start) * 1000)
    if bus:
        bus.emit(EventType.TOOL_END, "comparison", {"output": response.content}, duration_ms=duration)
    return response.content


# NOTE: 以下 @tool 函数预留给未来 AgentExecutor / bind_tools 模式使用，
# 当前 run_comparison 直接调用底层函数。

COMPARISON_TOOLS = [score_candidate_path, assess_topic_feasibility]


def run_comparison(direction_tree: DirectionTree) -> ComparisonMatrix:
    if not direction_tree.directions:
        return ComparisonMatrix(
            paths=[],
            dimensions_explained={
                "innovation": "研究方向的创新程度",
                "feasibility": "实施可行性",
                "impact": "潜在学术影响力",
            },
        )

    tree_text = _format_direction_tree(direction_tree)
    prompt = _COMPARISON_PROMPT.format(direction_tree_text=tree_text)

    bus = get_active_bus()
    if bus:
        bus.emit(EventType.LLM_PROMPT, "comparison", {"prompt": prompt, "direction_count": len(direction_tree.directions)})

    start = time.time()
    llm = get_structured_llm(ComparisonMatrix)
    result = llm.invoke(prompt)
    duration = int((time.time() - start) * 1000)

    if bus:
        bus.emit(EventType.LLM_RESPONSE, "comparison", {"response": f"返回 {len(result.paths)} 条路径"}, duration_ms=duration)

    if not result.dimensions_explained:
        result.dimensions_explained = {
            "innovation": "研究方向的创新程度",
            "feasibility": "实施可行性",
            "impact": "潜在学术影响力",
        }

    return result
