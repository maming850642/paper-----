from __future__ import annotations

import logging
import time

from langchain_core.tools import tool

from research_topic_copilot.events import EventType, get_active_bus
from research_topic_copilot.llm import get_structured_llm, get_llm
from research_topic_copilot.models import DirectionTree, LiteratureSet

logger = logging.getLogger(__name__)

_ABSTRACT_TRUNCATION_LIMIT = 500
_PAPERS_SUMMARY_TRUNCATION_LIMIT = 3000

_ANALYSIS_PROMPT = """你是一位文献分析专家。请根据以下文献集合，识别主要研究方向并构建方向树。

要求:
1. 将文献聚类为2-5个主要研究方向
2. 每个方向识别子方向
3. 判断研究热度趋势 (rising/stable/declining)
4. 识别研究空白 (gap_indicators)

文献列表:
{papers_text}

请严格以以下JSON格式输出，不要添加任何额外字段：
{{
  "directions": [
    {{
      "name": "方向名称",
      "paper_count": 10,
      "sub_directions": [{{"name": "子方向", "paper_count": 5}}],
      "hotness": "rising/stable/declining",
      "gap_indicators": ["空白1", "空白2"]
    }}
  ],
  "total_directions": 3,
  "coverage_ratio": 0.85
}}"""


def _format_papers_for_prompt(lit_set: LiteratureSet) -> str:
    lines: list[str] = []
    for i, paper in enumerate(lit_set.papers, 1):
        lines.append(
            f"[{i}] {paper.title} ({paper.year}) - {paper.source_tier.value}类\n"
            f"    摘要: {paper.abstract[:_ABSTRACT_TRUNCATION_LIMIT]}{'...' if len(paper.abstract) > _ABSTRACT_TRUNCATION_LIMIT else ''}"
        )
    return "\n\n".join(lines)


@tool
def analyze_research_trends(papers_summary: str) -> str:
    """Analyze research hotness trends from a summary of academic papers."""
    bus = get_active_bus()
    if bus:
        bus.emit(EventType.TOOL_START, "analysis", {"tool_name": "analyze_research_trends", "input": papers_summary})
    start = time.time()
    prompt = f"分析以下文献摘要的研究热度趋势，指出哪些方向在上升、稳定或下降：\n\n{papers_summary[:3000]}"
    response = get_llm().invoke(prompt)
    duration = int((time.time() - start) * 1000)
    if bus:
        bus.emit(EventType.TOOL_END, "analysis", {"output": response.content}, duration_ms=duration)
    return response.content


@tool
def identify_research_gaps(papers_summary: str) -> str:
    """Identify research gaps and innovation opportunities from academic papers."""
    bus = get_active_bus()
    if bus:
        bus.emit(EventType.TOOL_START, "analysis", {"tool_name": "identify_research_gaps", "input": papers_summary})
    start = time.time()
    prompt = f"分析以下文献摘要，识别研究空白和创新机会：\n\n{papers_summary[:3000]}"
    response = get_llm().invoke(prompt)
    duration = int((time.time() - start) * 1000)
    if bus:
        bus.emit(EventType.TOOL_END, "analysis", {"output": response.content}, duration_ms=duration)
    return response.content

# NOTE: 以上 @tool 函数预留给未来 AgentExecutor / bind_tools 模式使用，
# 当前 run_analysis 直接调用底层函数。
ANALYSIS_TOOLS = [analyze_research_trends, identify_research_gaps]


def run_analysis(lit_set: LiteratureSet) -> DirectionTree:
    if not lit_set.papers:
        return DirectionTree(
            directions=[],
            total_directions=0,
            coverage_ratio=0.0,
        )

    papers_text = _format_papers_for_prompt(lit_set)
    prompt = _ANALYSIS_PROMPT.format(papers_text=papers_text)

    bus = get_active_bus()
    if bus:
        bus.emit(EventType.LLM_PROMPT, "analysis", {"prompt": prompt, "paper_count": lit_set.total_count})
        logger.debug("Emitted LLM_PROMPT, prompt length: %d", len(prompt))

    logger.debug("Calling get_structured_llm, prompt length=%d", len(prompt))
    start = time.time()
    llm = get_structured_llm(DirectionTree)
    logger.debug("Invoking LLM...")
    result = llm.invoke(prompt)
    logger.debug("LLM returned %d directions", len(result.directions))
    duration = int((time.time() - start) * 1000)

    if bus:
        bus.emit(EventType.LLM_RESPONSE, "analysis", {"response": f"返回 {len(result.directions)} 个方向"}, duration_ms=duration)
        logger.debug("Emitted LLM_RESPONSE, duration: %dms", duration)

    if result.total_directions == 0:
        result.total_directions = len(result.directions)

    if result.coverage_ratio == 0.0 and result.total_directions > 0:
        classified = sum(d.paper_count for d in result.directions)
        result.coverage_ratio = min(round(classified / lit_set.total_count, 2), 1.0) if lit_set.total_count > 0 else 0.0

    return result
