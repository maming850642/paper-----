from __future__ import annotations

import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree
from rich.prompt import Prompt

from research_topic_copilot.agents.retrieval import extract_keywords, run_retrieval
from research_topic_copilot.agents.analysis import run_analysis
from research_topic_copilot.agents.comparison import run_comparison
from research_topic_copilot.agents.convergence import run_convergence
from research_topic_copilot.models import UserAction, UserFeedback
from research_topic_copilot.config import settings

console = Console()


def _display_literature(lit_set) -> None:
    table = Table(title=f"文献检索结果 ({lit_set.total_count} 篇)")
    table.add_column("#", style="dim", width=4)
    table.add_column("标题", style="bold")
    table.add_column("年份", justify="center")
    table.add_column("来源")
    table.add_column("级别", justify="center")
    table.add_column("作者")

    for i, paper in enumerate(lit_set.papers, 1):
        authors = paper.authors[:3]
        if len(paper.authors) > 3:
            authors.append("et al.")
        table.add_row(
            str(i),
            paper.title[:60] + ("..." if len(paper.title) > 60 else ""),
            str(paper.year),
            paper.source,
            paper.source_tier.value,
            ", ".join(authors),
        )

    console.print(table)

    dist = ", ".join(f"{k}: {v}" for k, v in lit_set.source_distribution.items())
    console.print(f"[dim]来源分布: {dist}[/dim]")
    console.print(f"[dim]查询关键词: {', '.join(lit_set.search_keywords)}[/dim]")


def _display_direction_tree(tree) -> None:
    rich_tree = Tree(f"[bold]研究方向树 ({tree.total_directions} 个方向, 覆盖率 {tree.coverage_ratio:.0%})")

    for d in tree.directions:
        hotness_icon = {"rising": "+", "stable": "=", "declining": "-"}.get(d.hotness.value, "?")
        branch = rich_tree.add(f"[bold]{d.name}[/bold] ({d.paper_count}篇) [{hotness_icon}]")

        for sub in d.sub_directions:
            branch.add(f"{sub.name} ({sub.paper_count}篇)")

        if d.gap_indicators:
            gap_branch = branch.add("[dim]研究空白[/dim]")
            for gap in d.gap_indicators:
                gap_branch.add(f"[dim]- {gap}[/dim]")

    console.print(rich_tree)


def _display_comparison(matrix) -> None:
    table = Table(title="候选路径比较矩阵")
    table.add_column("路径", style="bold")
    for dim in ["innovation", "feasibility", "impact"]:
        label = matrix.dimensions_explained.get(dim, dim)
        table.add_column(label, justify="center")
    table.add_column("优势")
    table.add_column("劣势")

    for path in matrix.paths:
        scores = [f"{path.scores.get(d, 0):.1f}" for d in ["innovation", "feasibility", "impact"]]
        strengths = "; ".join(path.strengths[:2]) if path.strengths else "-"
        weaknesses = "; ".join(path.weaknesses[:2]) if path.weaknesses else "-"
        table.add_row(
            path.title[:40] + ("..." if len(path.title) > 40 else ""),
            *scores,
            strengths[:40],
            weaknesses[:40],
        )

    console.print(table)

    for path in matrix.paths:
        console.print(Panel(
            f"{path.description}\n\n"
            f"[bold]评分:[/bold] " + " | ".join(f"{k}={v:.1f}" for k, v in path.scores.items()),
            title=path.title,
            expand=False,
        ))


def _display_recommendations(recs) -> None:
    for i, rec in enumerate(recs, 1):
        rationale_lines = []
        for r in rec.rationale:
            evidence_count = len(r.evidence)
            rationale_lines.append(
                f"  [bold]论点:[/bold] {r.claim}\n"
                f"  [bold]推理:[/bold] {r.reasoning}\n"
                f"  [bold]证据数:[/bold] {evidence_count}"
            )

        feasibility_text = ""
        if rec.feasibility:
            feasibility_text = (
                f"\n\n[bold]可行性:[/bold]\n"
                f"  数据可用性: {rec.feasibility.data_availability}\n"
                f"  方法基础: {rec.feasibility.method_basis}\n"
                f"  风险因素: {', '.join(rec.feasibility.risk_factors) if rec.feasibility.risk_factors else '无'}"
            )

        confidence_tag = f" [dim red][低置信度 {rec.confidence_score:.0%}][/dim red]" if rec.confidence_score < settings.min_confidence_threshold else ""
        console.print(Panel(
            f"[bold]研究问题:[/bold] {rec.research_question}{confidence_tag}\n\n"
            f"[bold]置信度:[/bold] {rec.confidence_score:.2f}\n\n"
            f"[bold]证据链:[/bold]\n" + "\n".join(rationale_lines)
            + feasibility_text,
            title=f"Top-{i}: {rec.topic_title}",
            subtitle=f"分析文献数: {rec.total_papers_analyzed}",
            expand=False,
        ))


def _prompt_user_action(stage_name: str, can_back: list[str] | None = None) -> UserFeedback:
    console.print(f"\n[bold cyan][{stage_name}阶段完成][/bold cyan]")
    console.print("请选择操作:")
    console.print("  1. 继续到下一阶段")
    console.print("  2. 调整当前阶段")
    if can_back:
        for i, s in enumerate(can_back, 3):
            console.print(f"  {i}. 回溯到 {s} 阶段")

    choice = Prompt.ask("请输入选项编号", default="1")

    if choice == "1":
        return {"action": UserAction.APPROVE, "back_to": None, "message": None}
    elif choice == "2":
        msg = Prompt.ask("请输入调整意见（可选）", default="")
        return {"action": UserAction.REVISE, "back_to": None, "message": msg or None}
    elif can_back:
        try:
            idx = int(choice) - 3
            if 0 <= idx < len(can_back):
                return {"action": UserAction.BACK, "back_to": can_back[idx], "message": None}
        except ValueError:
            pass

    return {"action": UserAction.APPROVE, "back_to": None, "message": None}


def run_interactive() -> None:
    console.print(Panel(
        "[bold]科研选题副驾[/bold]\n"
        "输入您的研究兴趣，系统将协助您完成选题决策。",
        title="Research Topic Copilot",
        expand=False,
    ))

    user_input = Prompt.ask("请描述您的研究兴趣")
    if not user_input.strip():
        console.print("[red]输入不能为空[/red]")
        return

    console.print("\n[bold]--- 阶段1: 文献检索 ---[/bold]")
    lit_set = run_retrieval(user_input)
    _display_literature(lit_set)

    if lit_set.total_count == 0:
        console.print("[yellow]未检索到相关文献，请调整关键词后重试[/yellow]")
        return

    feedback = _prompt_user_action("检索", can_back=[])
    if feedback["action"] == UserAction.REVISE:
        new_input = Prompt.ask("请输入新的研究兴趣描述", default=user_input)
        lit_set = run_retrieval(new_input)
        _display_literature(lit_set)

    console.print("\n[bold]--- 阶段2: 方向分析 ---[/bold]")
    direction_tree = run_analysis(lit_set)
    _display_direction_tree(direction_tree)

    feedback = _prompt_user_action("分析", can_back=["retrieval"])
    if feedback["action"] == UserAction.REVISE:
        direction_tree = run_analysis(lit_set)
        _display_direction_tree(direction_tree)
    elif feedback["action"] == UserAction.BACK:
        console.print("[yellow]回溯到检索阶段，CLI模式下请重新启动[/yellow]")
        return

    console.print("\n[bold]--- 阶段3: 路径比较 ---[/bold]")
    matrix = run_comparison(direction_tree)
    _display_comparison(matrix)

    feedback = _prompt_user_action("比较", can_back=["analysis", "retrieval"])
    if feedback["action"] == UserAction.REVISE:
        matrix = run_comparison(direction_tree)
        _display_comparison(matrix)
    elif feedback["action"] == UserAction.BACK:
        console.print("[yellow]回溯到之前的阶段，CLI模式下请重新启动[/yellow]")
        return

    console.print("\n[bold]--- 阶段4: 选题收敛 ---[/bold]")
    recommendations = run_convergence(matrix, user_feedback=feedback)
    _display_recommendations(recommendations)

    console.print("\n[bold green]选题建议生成完毕[/bold green]")


def main() -> None:
    try:
        run_interactive()
    except KeyboardInterrupt:
        console.print("\n[dim]已退出[/dim]")
        sys.exit(0)


if __name__ == "__main__":
    main()
