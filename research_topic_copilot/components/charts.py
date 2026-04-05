from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from research_topic_copilot.models import ComparisonMatrix, RationaleItem

try:
    import graphviz
    HAS_GRAPHVIZ = True
except ImportError:
    HAS_GRAPHVIZ = False

SOURCE_COLORS: dict[str, str] = {
    "arxiv": "#B71C1C",
    "pubmed": "#1565C0",
    "semantic_scholar": "#2E7D32",
}


def create_source_distribution_pie(source_distribution: dict[str, int]) -> go.Figure:
    if not source_distribution:
        return go.Figure()

    labels = list(source_distribution.keys())
    values = list(source_distribution.values())
    colors = [SOURCE_COLORS.get(label, "#999999") for label in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                marker=dict(colors=colors),
            )
        ]
    )
    return fig


def create_comparison_bar_chart(matrix: ComparisonMatrix) -> go.Figure:
    if not matrix.paths:
        return go.Figure()

    score_keys = list(matrix.paths[0].scores.keys())

    dim_labels = score_keys
    if matrix.dimensions_explained:
        dim_labels = [matrix.dimensions_explained.get(k, k) for k in score_keys]

    records = []
    for path in matrix.paths:
        for key, dim_label in zip(score_keys, dim_labels):
            records.append(
                {"dimension": dim_label, "score": path.scores.get(key, 0.0), "path": path.title}
            )

    df = pd.DataFrame(records)
    fig = px.bar(df, x="dimension", y="score", color="path", barmode="group")
    return fig


def create_rationale_text(rationale: list[RationaleItem]) -> str:
    if not rationale:
        return ""

    parts = []
    for item in rationale:
        evidence_count = len(item.evidence)
        parts.append(
            f"**论点**: {item.claim}\n**推理**: {item.reasoning}\n**证据**: {evidence_count}篇文献"
        )

    return "\n\n".join(parts)


def create_rationale_graph(rationale: list[RationaleItem]) -> graphviz.Digraph | None:
    """创建证据链流程图。需要系统安装 graphviz 二进制。"""
    if not HAS_GRAPHVIZ or not rationale:
        return None

    dot = graphviz.Digraph(comment="证据链", format="png")
    dot.attr(rankdir="TB", bgcolor="transparent")

    for i, item in enumerate(rationale):
        claim_id = f"claim_{i}"
        dot.node(claim_id, item.claim[:50], shape="box", style="rounded", fillcolor="#E3F2FD", fontsize="10")

        reasoning_id = f"reasoning_{i}"
        dot.node(reasoning_id, item.reasoning[:50], shape="ellipse", fillcolor="#FFF3E0", fontsize="10")
        dot.edge(claim_id, reasoning_id, label="推理", fontsize="8")

        for j, ev in enumerate(item.evidence):
            ev_id = f"evidence_{i}_{j}"
            dot.node(ev_id, f"{ev.title[:30]} ({ev.year})", shape="note", fillcolor="#E8F5E9", fontsize="8")
            dot.edge(ev_id, claim_id, label="支撑", fontsize="8")

    return dot
