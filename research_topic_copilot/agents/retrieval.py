from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_core.tools import tool

from research_topic_copilot.events import EventType, get_active_bus
from research_topic_copilot.mock_data import query_mock_papers
from research_topic_copilot.models import LiteratureSet, Paper

logger = logging.getLogger(__name__)

_KEYWORDS_PREVIEW_LIMIT = 10

_STOPWORDS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个",
    "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
    "自己", "这", "他", "她", "它", "们", "那", "些", "什么", "怎么", "如何",
    "哪些", "想", "知道", "希望", "能", "可以", "应该", "需要", "特别", "尤其是",
    "关于", "对于", "通过", "进行", "使用", "利用", "基于", "应用", "研究",
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "used", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "as", "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "each",
    "every", "both", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "just", "because", "but", "and", "or", "if", "while", "about", "up",
    "its", "it", "this", "that", "these", "those", "i", "me", "my", "we",
    "our", "you", "your", "he", "him", "his", "she", "her", "they", "them",
    "their", "what", "which", "who", "whom",
}

_TOPIC_DOMAINS = {
    "大模型": ["大模型", "大语言模型", "LLM", "language model", "large language model", "GPT", "BERT", "Transformer", "foundation model", "基座模型", "预训练模型"],
    "医疗": ["医疗", "医学", "临床", "诊断", "疾病", "healthcare", "medical", "clinical", "diagnosis", "hospital", "患者", "病人", "治疗", "药物"],
    "罕见病": ["罕见病", "稀有病", "rare disease", "少见病", "孤儿药"],
    "人工智能": ["人工智能", "AI", "artificial intelligence", "机器学习", "深度学习", "神经网络"],
    "自然语言处理": ["自然语言处理", "NLP", "natural language processing", "文本", "语言模型", "语义", "文本生成"],
    "知识图谱": ["知识图谱", "knowledge graph", "图谱", "三元组", "实体关系", "本体"],
    "推荐系统": ["推荐系统", "recommendation", "个性化", "协同过滤", "推荐算法"],
    "计算机视觉": ["计算机视觉", "图像识别", "目标检测", "computer vision", "image", "视觉", "图像"],
    "强化学习": ["强化学习", "reinforcement learning", "奖励", "策略", "RL", "智能体"],
    "联邦学习": ["联邦学习", "federated learning", "隐私", "分布式", "数据隔离"],
    "多模态": ["多模态", "multimodal", "融合", "视觉语言", "图文"],
    "可解释性": ["可解释", "explainable", "XAI", "透明", "可信赖", "黑盒"],
    "少样本学习": ["少样本", "few-shot", "小样本", "low-resource", "数据稀缺"],
    "合成数据": ["合成数据", "synthetic data", "数据增强", "data augmentation", "生成数据"],
    "提示工程": ["提示工程", "prompt engineering", "prompt", "指令", "in-context learning"],
    "微调": ["微调", "fine-tuning", "fine-tune", "参数高效", "LoRA", "适配器"],
    "知识蒸馏": ["知识蒸馏", "knowledge distillation", "蒸馏", "压缩", "轻量化"],
    "图神经网络": ["图神经网络", "GNN", "graph neural network", "图卷积", "消息传递"],
    "区块链": ["区块链", "blockchain", "智能合约", "去中心化", "链上"],
    "量子计算": ["量子计算", "quantum computing", "量子", "qubit", "量子算法"],
}


def extract_keywords(user_input: str) -> list[str]:
    raw = user_input.strip()
    if not raw:
        return []

    keywords: list[str] = []

    matched_domains: set[str] = set()
    for domain, terms in _TOPIC_DOMAINS.items():
        for term in terms:
            if term.lower() in raw.lower():
                matched_domains.add(domain)
                break

    for domain in matched_domains:
        keywords.append(domain)

    delimiters = ["，", "、", "；", ",", ";", "\n", "。", "！", "？", ".", "!", "?"]
    tokens = [raw]
    for d in delimiters:
        expanded: list[str] = []
        for t in tokens:
            expanded.extend(t.split(d))
        tokens = expanded

    for t in tokens:
        cleaned = t.strip()
        if 2 <= len(cleaned) <= 20:
            if cleaned.lower() not in _STOPWORDS and cleaned not in keywords:
                if not any(cleaned in domain for domain in matched_domains):
                    keywords.append(cleaned)

    if not keywords:
        words = re.findall(r'[\u4e00-\u9fff]{2,4}|[a-zA-Z][a-zA-Z0-9_-]{1,}', raw)
        for w in words:
            if w.lower() not in _STOPWORDS and w not in keywords:
                keywords.append(w)

    return keywords


def _deduplicate(papers: list[Paper]) -> list[Paper]:
    seen: set[str] = set()
    unique: list[Paper] = []
    for p in papers:
        normalized = p.title.lower().strip()
        if normalized not in seen:
            seen.add(normalized)
            unique.append(p)
    return unique


def _query_source_with_events(keywords: list[str], source: str) -> list[Paper]:
    bus = get_active_bus()
    if bus:
        bus.emit(EventType.TOOL_START, "retrieval", {"tool_name": f"query_{source}", "input": str(keywords[:_KEYWORDS_PREVIEW_LIMIT])})

    start = time.time()
    papers = query_mock_papers(keywords, source=source)
    duration = int((time.time() - start) * 1000)

    if bus:
        bus.emit(EventType.TOOL_END, "retrieval", {"output": f"{len(papers)} papers"}, duration_ms=duration)

    return papers


# NOTE: 以下 @tool 函数为 LangChain Tool Calling 预留接口。
# 当前 graph_runner 采用直接调用模式，未通过 AgentExecutor 驱动。
# 迁移到真实 LLM Agent 时可通过 RETRIEVAL_TOOLS 绑定到 LLM 使用。


@tool
def query_arxiv_tool(keywords: list[str]) -> str:
    """Search arXiv academic paper database for research papers."""
    papers = query_mock_papers(keywords, source="arxiv")
    return json.dumps([{"title": p.title, "abstract": p.abstract, "year": p.year, "source_tier": p.source_tier.value} for p in papers], ensure_ascii=False)


@tool
def query_pubmed_tool(keywords: list[str]) -> str:
    """Search PubMed medical literature database for research papers."""
    papers = query_mock_papers(keywords, source="pubmed")
    return json.dumps([{"title": p.title, "abstract": p.abstract, "year": p.year, "source_tier": p.source_tier.value} for p in papers], ensure_ascii=False)


@tool
def query_semantic_scholar_tool(keywords: list[str]) -> str:
    """Search Semantic Scholar academic search engine for research papers."""
    papers = query_mock_papers(keywords, source="semantic_scholar")
    return json.dumps([{"title": p.title, "abstract": p.abstract, "year": p.year, "source_tier": p.source_tier.value} for p in papers], ensure_ascii=False)


@tool
def extract_research_keywords_tool(text: str) -> str:
    """Extract academic research keywords from user input text."""
    keywords = extract_keywords(text)
    return json.dumps(keywords, ensure_ascii=False)


def run_retrieval(user_input: str) -> LiteratureSet:
    bus = get_active_bus()
    logger.debug("Starting retrieval, input length: %d", len(user_input))
    if bus:
        bus.emit(EventType.TOOL_START, "retrieval", {"tool_name": "extract_keywords", "input": user_input[:100]})
        logger.debug("Emitted TOOL_START for extract_keywords")

    keywords = extract_keywords(user_input)
    logger.debug("Extracted keywords: %s", keywords)

    if bus:
        bus.emit(EventType.TOOL_END, "retrieval", {"output": f"keywords: {keywords}"})
        logger.debug("Emitted TOOL_END for extract_keywords")

    if not keywords:
        return LiteratureSet(
            papers=[],
            total_count=0,
            source_distribution={},
            search_keywords=[],
        )

    # 并行查询三个数据源
    all_results: list[Paper] = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(_query_source_with_events, keywords, source): source
            for source in ["arxiv", "pubmed", "semantic_scholar"]
        }
        for future in as_completed(futures):
            try:
                all_results.extend(future.result())
            except Exception as e:
                source = futures[future]
                logger.error("Failed to query %s: %s", source, e)

    all_papers = _deduplicate(all_results)

    source_dist: dict[str, int] = {}
    for p in all_papers:
        source_dist[p.source] = source_dist.get(p.source, 0) + 1

    return LiteratureSet(
        papers=all_papers,
        total_count=len(all_papers),
        source_distribution=source_dist,
        search_keywords=keywords,
    )


# NOTE: 以下 @tool 函数预留给未来 AgentExecutor / bind_tools 模式使用，
# 当前 run_retrieval 直接调用底层函数。

RETRIEVAL_TOOLS = [query_arxiv_tool, query_pubmed_tool, query_semantic_scholar_tool, extract_research_keywords_tool]
