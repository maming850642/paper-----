from __future__ import annotations

import time

from pydantic import BaseModel, Field
from langchain_core.tools import tool

from research_topic_copilot.config import settings
from research_topic_copilot.events import EventType, get_active_bus
from research_topic_copilot.llm import get_structured_llm, get_llm
from research_topic_copilot.models import (
    ComparisonMatrix,
    TopicRecommendation,
    UserFeedback,
)

_CONVERGENCE_PROMPT = """你是一位科研选题顾问。请根据以下候选路径比较矩阵和用户反馈，生成最终选题建议。

要求:
1. 综合评分排序，选出Top-{top_k}选题
2. 为每个选题构建完整证据链 (rationale):
   - claim: 核心论点
   - evidence: 支撑文献引用
   - reasoning: 推理过程
3. 评估可行性: 数据可用性、方法基础、风险因素
4. 计算置信度 (0.0-1.0)
5. 列出备选路径

候选路径比较矩阵:
{comparison_text}

用户反馈:
{feedback_text}

请严格以以下JSON格式输出，不要添加任何额外字段：
{{
  "recommendations": [
    {{
      "topic_title": "选题标题",
      "research_question": "研究问题",
      "rationale": [{{"claim": "论点", "evidence": [{{"title": "文献", "authors": ["作者"], "year": 2024, "source": "arxiv", "source_tier": "A"}}], "reasoning": "推理过程"}}],
      "confidence_score": 0.85,
      "feasibility": {{"data_availability": "数据可用性", "method_basis": "方法基础", "risk_factors": ["风险1"]}}
    }}
  ]
}}"""


class RecommendationWrapper(BaseModel):
    recommendations: list[TopicRecommendation] = Field(default_factory=list)


def _format_comparison(matrix: ComparisonMatrix) -> str:
    lines: list[str] = []
    for i, path in enumerate(matrix.paths, 1):
        scores = ", ".join(f"{k}={v:.1f}" for k, v in path.scores.items())
        strengths = "; ".join(path.strengths) if path.strengths else "无"
        weaknesses = "; ".join(path.weaknesses) if path.weaknesses else "无"
        lines.append(
            f"路径{i}: {path.title}\n"
            f"  描述: {path.description}\n"
            f"  评分: {scores}\n"
            f"  优势: {strengths}\n"
            f"  劣势: {weaknesses}"
        )
    return "\n\n".join(lines)


def _format_feedback(feedback: UserFeedback | None) -> str:
    if not feedback:
        return "无特殊反馈"
    parts = [f"动作: {feedback.get('action', 'unknown')}"]
    if feedback.get("message"):
        parts.append(f"意见: {feedback['message']}")
    return " | ".join(parts)


@tool
def assess_feasibility_detailed(topic_description: str) -> str:
    """Perform a detailed feasibility assessment for a research topic."""
    bus = get_active_bus()
    if bus:
        bus.emit(EventType.TOOL_START, "convergence", {"tool_name": "assess_feasibility_detailed", "input": topic_description})
    start = time.time()
    prompt = f"对以下研究选题进行详细的可行性评估，包括数据可获得性、方法基础和风险因素：\n\n{topic_description}"
    response = get_llm().invoke(prompt)
    duration = int((time.time() - start) * 1000)
    if bus:
        bus.emit(EventType.TOOL_END, "convergence", {"output": response.content}, duration_ms=duration)
    return response.content


# NOTE: 以下 @tool 函数预留给未来 AgentExecutor / bind_tools 模式使用，
# 当前 run_convergence 直接调用底层函数。

CONVERGENCE_TOOLS = [assess_feasibility_detailed]


def run_convergence(
    matrix: ComparisonMatrix,
    user_feedback: UserFeedback | None = None,
    top_k: int | None = None,
) -> list[TopicRecommendation]:
    if not matrix.paths:
        return []

    k = top_k or settings.default_top_k
    comparison_text = _format_comparison(matrix)
    feedback_text = _format_feedback(user_feedback)

    prompt = _CONVERGENCE_PROMPT.format(
        top_k=k,
        comparison_text=comparison_text,
        feedback_text=feedback_text,
    )

    bus = get_active_bus()
    if bus:
        bus.emit(EventType.LLM_PROMPT, "convergence", {"prompt": prompt, "path_count": len(matrix.paths)})

    start = time.time()
    structured_llm = get_structured_llm(RecommendationWrapper)
    result = structured_llm.invoke(prompt)
    duration = int((time.time() - start) * 1000)

    recs = result.recommendations if hasattr(result, "recommendations") else []
    recs.sort(key=lambda r: r.confidence_score, reverse=True)

    if bus:
        bus.emit(EventType.LLM_RESPONSE, "convergence", {"response": f"返回 {len(recs)} 条建议"}, duration_ms=duration)

    return recs[:k]
