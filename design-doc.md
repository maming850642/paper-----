# 科研选题副驾系统 -- 设计与实施文档 v0.0.4

**版本**: v0.0.4
**日期**: 2026-04-05
**分支**: v0.0.4

---

## 一、项目概述

### 1.1 项目目的

科研选题副驾（Research Topic Copilot）是一个基于多 Agent 协作的研究选题辅助系统。面向博士后/青年研究员，用户输入研究兴趣的自然语言描述后，系统通过四阶段工作流自动完成文献检索、方向梳理、路径比较和选题收敛，最终输出带有完整证据链的选题建议。

### 1.2 核心设计理念

副驾式多 Agent 协作系统 -- 全程需用户确认，确保研究方向可控、结果可信。每个阶段完成后等待用户确认，支持调整和回溯。

### 1.3 技术栈

| 组件 | 技术选型 | 版本要求 |
|------|----------|----------|
| 编程语言 | Python | >= 3.11 |
| LLM 框架 | LangChain + LangGraph | >= 0.3 / >= 0.2 |
| LLM 后端 | OpenAI 兼容接口（阿里云 DashScope / Ollama / vLLM） | -- |
| 数据验证 | Pydantic v2 | >= 2.0 |
| 配置管理 | pydantic-settings | >= 2.0 |
| Web 界面 | Streamlit | >= 1.35 |
| 图表可视化 | Plotly | >= 5.18 |
| 证据链流程图 | graphviz（可选） | >= 0.20 |
| 学术 API | 模拟数据（架构验证阶段） | -- |

### 1.4 系统边界

**系统输入**：用户自然语言描述的研究兴趣（自由文本，支持中/英文）。

**系统输出**：包含完整证据链的选题建议（Top-K，默认 Top-3），按置信度降序排列。

**系统不做的事情**：
- 不获取全文，只处理文献摘要
- 不评估研究者的个人能力匹配度
- 不维护跨会话状态
- 不替代领域专家判断
- 不提供经费/资源/时间规划
- 不做实验设计、论文写作、项目管理

---

## 二、系统架构

### 2.1 整体架构描述

系统采用 **GraphRunner 驱动的直接调用架构**。GraphRunner 作为核心编排器，直接调用各 Agent 函数执行工作流，通过 LangGraph 的 MemorySaver 实现状态持久化（checkpoint）。

与原始设计（LangGraph StateGraph 多节点 + 条件路由）不同，当前实现将图简化为仅用于 checkpoint 的空壳图（单 `_noop` 节点），工作流推进完全由 GraphRunner 方法级调用控制。这一设计选择的原因是：Streamlit 的 rerun 机制与 LangGraph 的 interrupt_before 模式不兼容，直接方法调用更适合 Web 交互模式。

```
                          +-------------------+
                          |   Streamlit app   |
                          |     (app.py)      |
                          +--------+----------+
                                   |
                          +--------v----------+
                          |   GraphRunner     |
                          | (graph_runner.py) |
                          +---+---+---+---+---+
                              |   |   |   |
                 +------------+   |   |   +------------+
                 |                |   |                |
          +------v-----+  +------v---v------+  +------v------+
          |  Retrieval  |  |    Analysis    |  |  Comparison |
          |   Agent     |  |     Agent      |  |    Agent    |
          +------+------+  +-------+--------+  +------+------+
                 |                   |                  |
          +------v-----+     +------v------+    +------v------+
          | mock_data  |     |  LLM        |    |  LLM        |
          | (模拟 API) |     | (结构化输出) |    | (结构化输出) |
          +------------+     +-------------+    +-------------+
                                                      |
                                               +------v------+
                                               | Convergence  |
                                               |   Agent      |
                                               +------+-------+
                                                      |
                                               +------v------+
                                               |  LLM        |
                                               | (结构化输出) |
                                               +-------------+
```

### 2.2 模块划分

```
research_topic_copilot/
  __init__.py                  # 包初始化（空文件）
  models.py                    # Pydantic 数据模型 + 阶段常量
  config.py                    # pydantic-settings 配置管理
  llm.py                       # LLM 实例管理（单例，线程安全）
  events.py                    # 事件总线系统（EventBus + EventType）
  callbacks.py                 # LangChain 回调处理器（事件桥接）
  mock_data.py                 # 模拟学术 API（24 篇预定义论文）
  graph.py                     # 最小化 LangGraph 图（仅用于 checkpoint）
  graph_runner.py              # 工作流编排器（核心调度）
  app.py                       # Streamlit Web 入口
  cli.py                       # CLI 交互入口（Rich）
  agents/
    __init__.py                # 包初始化（空文件）
    retrieval.py               # 检索 Agent（纯逻辑，不调 LLM）
    analysis.py                # 分析 Agent（LLM 结构化输出）
    comparison.py              # 比较 Agent（LLM 结构化输出）
    convergence.py             # 收敛 Agent（LLM 结构化输出）
  components/
    __init__.py                # 包初始化（空文件）
    sidebar.py                 # 侧边栏导航 + 进度指示
    retrieval_ui.py            # 检索阶段 UI
    analysis_ui.py             # 分析阶段 UI
    comparison_ui.py           # 比较阶段 UI
    convergence_ui.py          # 收敛阶段 UI
    charts.py                  # Plotly 图表 + graphviz 证据链
    reasoning_panel.py         # 推理过程可视化面板
tests/
  __init__.py
  test_models.py               # 数据模型测试
  test_agents.py               # Agent 单元测试
  test_graph.py                # 工作流测试（注：引用了已不存在的旧 API）
  test_graph_runner.py         # 图执行器测试
  test_charts.py               # 图表组件测试
```

### 2.3 双入口设计

系统提供两个入口：
- **Web 模式**：`streamlit run research_topic_copilot/app.py`，完整功能，支持回溯和状态持久化
- **CLI 模式**：`python -m research_topic_copilot.cli`，线性交互，回溯需重新启动（没有测试）

---

## 三、核心模块详细设计

### 3.1 数据模型层（models.py）

**职责**：定义所有 Pydantic 数据结构、枚举类型、LangGraph 状态类型及阶段常量。

**核心枚举**：

| 枚举 | 值 | 说明 |
|------|----|------|
| `SourceTier` | A / B / C | 来源分级（顶级/知名/一般），对应权重 1.0 / 0.7 / 0.4 |
| `Hotness` | rising / stable / declining | 研究热度趋势 |
| `UserAction` | approve / revise / back | 用户操作类型 |

**数据模型继承链**：

```
Paper (完整论文)
PaperRef (论文引用，精简版，无 abstract)

LiteratureSet (文献集合)
  - papers: list[Paper]
  - total_count: int
  - source_distribution: dict[str, int]
  - search_keywords: list[str]

SubDirection -> Direction -> DirectionTree (方向树)
  Direction:
    - name, paper_count
    - sub_directions: list[SubDirection]
    - hotness: Hotness
    - gap_indicators: list[str]

CandidatePath -> ComparisonMatrix (比较矩阵)
  CandidatePath:
    - title, description
    - scores: dict[str, float]  (innovation/feasibility/impact)
    - evidence: list[PaperRef]
    - strengths, weaknesses: list[str]

RationaleItem + Feasibility + AlternativeTopic -> TopicRecommendation (选题建议)
  TopicRecommendation:
    - topic_title, research_question
    - rationale: list[RationaleItem]
    - confidence_score: float
    - feasibility: Feasibility | None
    - alternative_paths: list[AlternativeTopic] | None
    - total_papers_analyzed: int
    - generation_timestamp, session_id
```

**LangGraph 状态**：

```python
class ResearchTopicState(TypedDict, total=False):
    user_input: str
    session_id: str
    extracted_keywords: list[str]
    literature_set: LiteratureSet | None
    direction_tree: DirectionTree | None
    comparison_matrix: ComparisonMatrix | None
    recommendations: list[TopicRecommendation] | None
    user_feedback: UserFeedback | None
    current_stage: str
    messages: Annotated[list[str], operator.add]  # 累积追加
    error_message: str
```

**阶段常量**：

| 常量 | 值 | 说明 |
|------|----|------|
| `STAGE_INPUT` | `"input"` | 初始输入状态 |
| `STAGE_RETRIEVAL_DONE` | `"retrieval_done"` | 检索完成 |
| `STAGE_ANALYSIS_DONE` | `"analysis_done"` | 分析完成 |
| `STAGE_COMPARISON_DONE` | `"comparison_done"` | 比较完成 |
| `STAGE_DONE` | `"done"` | 全部完成 |

此外定义了 `NODE_FIELD_MAP` 映射各节点到需要清除的字段列表，用于回溯时清理下游状态。

### 3.2 配置管理（config.py）

**职责**：通过 pydantic-settings 从 `.env` 文件加载所有可配置项。

**配置项**：

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `openai_api_key` | `"ollama"` | OpenAI 兼容 API Key |
| `openai_api_base` | `"http://localhost:11434/v1"` | API 基础地址 |
| `openai_model_name` | `"qwen2.5:7b"` | 模型名称 |
| `openai_timeout` | `120` | 请求超时（秒） |
| `temperature` | `0.3` | LLM 温度 |
| `max_tokens` | `4096` | 最大生成 token 数 |
| `default_top_k` | `3` | 默认推荐数量 |
| `min_confidence_threshold` | `0.3` | 最低置信度阈值 |
| `competitive_gap` | `0.05` | 竞争性建议判定差距 |

配置从 `.env` 文件自动加载，模块级实例化为 `settings` 单例。

### 3.3 LLM 管理（llm.py）

**职责**：管理 LLM 实例的生命周期，提供三种 LLM 接口。

**设计要点**：
- 使用双重检查锁定（double-checked locking）实现线程安全的单例模式
- 模块级变量 `_llm_instance` + `_llm_lock` 保证多线程安全

**三个接口**：

| 函数 | 返回类型 | 用途 |
|------|----------|------|
| `get_llm()` | `ChatOpenAI` | 获取原始 LLM 实例 |
| `get_structured_llm(schema)` | `ChatOpenAI` (with_structured_output) | 结构化输出，绑定 Pydantic 模型 |
| `get_tool_llm(tools)` | `ChatOpenAI` (bind_tools) | 工具调用模式（预留，当前未使用） |

### 3.4 事件系统（events.py + callbacks.py）

**职责**：提供 Agent 执行过程的事件追踪能力，用于前端推理过程可视化。

**事件类型**（EventType 枚举）：

| 类型 | 触发时机 |
|------|----------|
| `AGENT_START` / `AGENT_END` | Agent 节点开始/结束 |
| `LLM_PROMPT` / `LLM_RESPONSE` | LLM 调用发送/返回 |
| `TOOL_START` / `TOOL_END` | 工具调用开始/结束 |
| `ERROR` | 发生错误 |

**EventBus 类**：
- 维护 `_events: list[AgentEvent]` 事件列表
- 提供 `emit()`、`get_events()`、`get_agent_names()` 等方法
- 提供 `total_duration_ms()` 和 `tool_call_count()` 统计方法
- 全局变量 `_active_bus` 提供 Agent 侧获取当前 EventBus 的能力（线程安全隐患，代码注释已标注）

**ResearchCallbackHandler**：
- 继承 LangChain 的 `BaseCallbackHandler`
- 将 LangChain 的回调事件桥接到 EventBus
- 追踪 Agent 节点名称（通过 `on_chain_start/end` 检测 `_AGENT_NODE_NAMES`）
- 自动计算各操作耗时

### 3.5 工作流图（graph.py）

**职责**：构建最小化 LangGraph 图，仅用于 checkpoint 状态管理。

**当前实现**：
- 单节点 `_noop`（lambda state: {}），入口直连 END
- 编译时附加 `MemorySaver` 作为 checkpointer
- 提供 `clear_from_stage()` 工具函数，用于回溯时清除指定阶段及其后续阶段的输出数据

**设计决策说明**：

原始设计文档定义了完整的 StateGraph（retrieval/analysis/comparison/convergence 四个节点 + 条件路由 + interrupt_before）。但在 Streamlit 集成中发现 LangGraph 的 interrupt 模式与 Streamlit rerun 机制不兼容，因此将图简化为仅用于状态持久化的空壳。工作流推进由 `GraphRunner` 直接方法调用实现。

### 3.6 工作流编排器（graph_runner.py）

**职责**：核心调度器，封装 Agent 调用、状态持久化、事件发射和回溯逻辑。

**GraphRunner 类设计**：

```
GraphRunner
  属性:
    thread_id: str               # 会话唯一标识（UUID 前 8 位）
    _graph: CompiledStateGraph   # LangGraph 编译图（用于 checkpoint）
    _event_bus: EventBus | None  # 事件总线引用

  核心方法:
    get_state() -> dict          # 从 checkpoint 恢复当前状态
    get_current_stage() -> str   # 获取当前阶段名
    run_retrieval(user_input)    # 执行检索
    run_analysis()               # 执行分析
    run_comparison()             # 执行比较
    run_convergence()            # 执行收敛
    rollback_to(target_stage)    # 回溯到指定阶段
    reset()                      # 完全重置（新 thread_id + 新 graph）
```

**每个 run_xxx 方法的通用模式**：

1. 从 checkpoint 读取前置状态
2. 校验前置数据是否存在
3. 设置全局 EventBus（`set_active_bus`）
4. 发射 `AGENT_START` 事件
5. 调用对应 Agent 函数
6. 成功时：持久化结果 + 更新阶段 + 发射 `AGENT_END`
7. 失败时：持久化错误 + 设置 `xxx_failed` 阶段 + 发射 `ERROR`
8. finally 中清除全局 EventBus

**默认状态**（`_DEFAULT_STATE`）定义了所有字段的初始值。

**回溯机制**（`rollback_to`）：
- `STAGE_INPUT`：重置为完整默认状态
- 其他阶段：调用 `clear_from_stage()` 清除目标节点及下游数据
- 更新 `current_stage` 为目标阶段

### 3.7 检索 Agent（agents/retrieval.py）

**职责**：从用户输入提取关键词，并行查询三个模拟数据源，去重后返回 LiteratureSet。

**不调用 LLM**，纯逻辑实现。

**关键词提取算法**（`extract_keywords`）：

1. **领域词典匹配**：维护 `_TOPIC_DOMAINS` 字典（20 个领域，每个领域 8-12 个同义词/缩写），在用户输入中进行子串匹配
2. **分隔符切分**：使用中英文标点作为分隔符拆分输入
3. **停用词过滤**：维护 `_STOPWORDS` 集合（中文 30+ / 英文 70+ 个常见停用词）
4. **长度过滤**：保留 2-20 字符的 token
5. **兜底策略**：若前述步骤无结果，使用正则表达式提取中文 2-4 字词和英文单词

**并行检索**：
- 使用 `ThreadPoolExecutor(max_workers=3)` 并行查询 arXiv / PubMed / Semantic Scholar
- 每个数据源的查询通过 `_query_source_with_events` 包装，发射 TOOL_START/END 事件

**去重**：基于标题的 `lower().strip()` 归一化比较。

**Tool Calling 预留**：
- 定义了 `query_arxiv_tool`、`query_pubmed_tool`、`query_semantic_scholar_tool`、`extract_research_keywords_tool` 四个 `@tool` 函数
- 通过 `RETRIEVAL_TOOLS` 列表导出
- 当前未被 AgentExecutor 使用，预留给未来迁移

### 3.8 分析 Agent（agents/analysis.py）

**职责**：输入 LiteratureSet，调用 LLM 进行文献聚类和方向识别，输出 DirectionTree。

**LLM 交互**：
- 使用 `get_structured_llm(DirectionTree)` 约束输出
- Prompt 模板（`_ANALYSIS_PROMPT`）要求：聚类为 2-5 个方向、识别子方向、判断热度、找研究空白
- 每篇论文的摘要截断为 500 字符（`_ABSTRACT_TRUNCATION_LIMIT`）

**后处理**：
- 若 LLM 返回 `total_directions == 0`，自动修正为实际方向数
- 若 `coverage_ratio == 0.0`，根据方向论文数 / 总论文数计算

**Tool Calling 预留**：
- `analyze_research_trends`、`identify_research_gaps` 两个 `@tool` 函数
- 导出为 `ANALYSIS_TOOLS` 列表

### 3.9 比较 Agent（agents/comparison.py）

**职责**：输入 DirectionTree，调用 LLM 提取候选路径并进行多维度评估，输出 ComparisonMatrix。

**LLM 交互**：
- 使用 `get_structured_llm(ComparisonMatrix)` 约束输出
- 三个评分维度：innovation（创新性）/ feasibility（可行性）/ impact（影响力），范围 0.0-5.0
- Prompt 要求提取 2-5 条候选路径，为每条路径列出优劣势和支撑证据

**后处理**：
- 若 `dimensions_explained` 为空，填充默认维度说明

**Tool Calling 预留**：
- `score_candidate_path`、`assess_topic_feasibility` 两个 `@tool` 函数
- 导出为 `COMPARISON_TOOLS` 列表

### 3.10 收敛 Agent（agents/convergence.py）

**职责**：输入 ComparisonMatrix 和可选用户反馈，调用 LLM 生成最终选题建议。

**LLM 交互**：
- 使用 `get_structured_llm(RecommendationWrapper)` 约束输出
- `RecommendationWrapper` 是一个 Pydantic BaseModel 包装类，包含 `recommendations: list[TopicRecommendation]`
- Prompt 要求：综合评分排序、构建证据链、评估可行性、计算置信度、列出备选路径

**后处理**：
- 按 `confidence_score` 降序排序
- 截取前 `top_k`（默认 3）条

**Tool Calling 预留**：
- `assess_feasibility_detailed` 一个 `@tool` 函数
- 导出为 `CONVERGENCE_TOOLS` 列表

### 3.11 模拟学术 API（mock_data.py）

**职责**：提供 24 篇预定义的中文学术论文数据，用于架构验证阶段。

**数据内容**：
- 覆盖多个研究领域的论文，每篇包含完整标题、作者、长摘要、年份、来源、来源分级
- 来源分布：arxiv / pubmed / semantic_scholar 三类
- 来源分级：A / B / C 三级
- 年份范围：2024-2026

**查询接口**：
- `query_mock_papers(keywords, source)`：基于关键词子串匹配 + 来源过滤
- `query_arxiv(keywords)` / `query_pubmed(keywords)` / `query_semantic_scholar(keywords)`：按来源快捷查询

### 3.12 Streamlit 应用入口（app.py）

**职责**：Web 应用主入口，协调各 UI 组件和 GraphRunner。

**状态管理**：
- `st.session_state["runner"]`：GraphRunner 实例
- `st.session_state["event_bus"]`：EventBus 实例

**主流程**（`main()`）：
1. 渲染侧边栏，获取用户操作（回溯/重置）
2. 处理回滚确认对话框
3. 根据当前阶段分发到对应 UI 组件
4. 处理 UI 返回的动作（搜索/继续/重试/回溯/采纳）
5. 底部渲染推理过程面板

**调试信息**：侧边栏显示 API 配置信息（含掩码后的 API Key），生产环境应移除。

**导出功能**：采纳选题后可导出为 Markdown 文件。

### 3.13 前端组件层（components/）

#### sidebar.py

- 渲染五阶段进度指示器
- 已完成阶段可点击回溯
- 提供"重新开始"按钮
- 返回动作：`None`（无操作）/ 阶段名（回溯）/ `"reset"`（重置）

#### retrieval_ui.py

- **无数据时**：显示文本输入区 + "开始检索"按钮
- **有数据时**：显示关键词标签、文献表格（st.dataframe）、DOI 链接、来源分布饼图
- 返回动作：`""` / `"search"` / `"next"` / `"retry"`

#### analysis_ui.py

- **失败状态**：显示错误信息 + 重试/回溯按钮
- **正常状态**：显示方向卡片（st.expander），含子方向和研究空白
- 热度标签着色：Rising(绿) / Stable(蓝) / Declining(红)
- 返回动作：`""` / `"next"` / `"retry"`

#### comparison_ui.py

- **失败状态**：显示错误信息 + 重试/回溯按钮
- **正常状态**：分组柱状图（plotly）+ 对比表格 + 路径详情展开面板
- 显示维度说明和总分析文献数
- 返回动作：`""` / `"next"` / `"retry"`

#### convergence_ui.py

- **失败状态**：显示错误信息 + 重试/回溯按钮
- **正常状态**：Top-K 结果卡片，含研究问题、置信度进度条、证据链文本、可行性评估、备选路径
- 低置信度（< 0.3）时显示警告
- 返回动作：`None` / `"adopt"` / `"retry"`

#### charts.py

- `create_source_distribution_pie()`：来源分布饼图（plotly Pie）
- `create_comparison_bar_chart()`：分组柱状图对比候选路径评分（plotly Bar）
- `create_rationale_text()`：证据链文本生成
- `create_rationale_graph()`：证据链流程图（graphviz Digraph，需系统安装 graphviz 二进制）

#### reasoning_panel.py

- 渲染推理过程可展开面板
- 按 Agent 分组显示事件流
- 显示各工具调用的输入/输出/耗时
- 显示 LLM Prompt/Response
- 统计总 Agent 数、Tool 调用次数、总耗时

### 3.14 CLI 入口（cli.py）

**职责**：基于 Rich 的命令行交互入口。

**特点**：
- 线性执行，不支持真正的回溯（提示用户重新启动）
- 使用 Rich 的 Table / Tree / Panel 进行格式化输出
- 每阶段后提示用户选择操作：继续/调整/回溯

**局限**：CLI 模式下回溯仅显示提示信息，需用户手动重新启动。

---

## 四、数据流与关键流程

### 4.1 核心数据流

```
user_input (str)
  |
  v
extract_keywords() -> extracted_keywords: list[str]
  |
  v
query_mock_papers() x 3 (并行) -> LiteratureSet
  |   papers, total_count, source_distribution, search_keywords
  v
get_structured_llm(DirectionTree).invoke() -> DirectionTree
  |   directions[], total_directions, coverage_ratio
  v
get_structured_llm(ComparisonMatrix).invoke() -> ComparisonMatrix
  |   paths[], dimensions_explained
  v
get_structured_llm(RecommendationWrapper).invoke() -> list[TopicRecommendation]
      topic_title, research_question, rationale[], confidence_score,
      feasibility, alternative_paths
```

### 4.2 Web 模式用户交互流程

```
1. 用户打开页面 -> 显示输入框
2. 用户输入研究兴趣 -> 点击"开始检索"
   -> app.py 调用 runner.run_retrieval()
   -> 页面 rerun
3. 显示检索结果（文献表格 + 来源饼图）
   -> 用户点击"继续到分析"
   -> app.py 调用 runner.run_analysis()
   -> 页面 rerun
4. 显示方向分析结果（方向卡片 + 热度标签）
   -> 用户点击"继续到比较"
   -> app.py 调用 runner.run_comparison()
   -> 页面 rerun
5. 显示路径比较结果（柱状图 + 对比表格）
   -> 用户点击"继续到收敛"
   -> app.py 调用 runner.run_convergence()
   -> 页面 rerun
6. 显示选题建议（置信度 + 证据链 + 可行性）
   -> 用户点击"采纳" -> 可导出 Markdown
```

### 4.3 回溯流程

```
1. 用户在侧边栏点击已完成的阶段按钮
2. app.py 设置 _pending_rollback 到 session_state
3. 页面 rerun，渲染回滚确认对话框
4. 用户确认回滚
   -> runner.rollback_to(target_stage)
   -> 清除目标阶段之后的所有输出数据
   -> event_bus.clear()
   -> 页面 rerun
5. 显示目标阶段的界面
```

### 4.4 Agent 协作流程（事件追踪）

```
GraphRunner.run_xxx()
  |
  +-> set_active_bus(event_bus)
  +-> emit(AGENT_START)
  +-> Agent 内部:
  |     +-> emit(TOOL_START/TOOL_END)  (检索 Agent)
  |     +-> emit(LLM_PROMPT/LLM_RESPONSE)  (分析/比较/收敛 Agent)
  +-> emit(AGENT_END / ERROR)
  +-> set_active_bus(None)
```

---

## 五、配置与部署

### 5.1 环境配置

**环境变量**（`.env` 文件）：

```bash
# --- Ollama (默认) ---
OPENAI_API_KEY=ollama
OPENAI_API_BASE=http://localhost:11434/v1
OPENAI_MODEL_NAME=qwen2.5:7b

# --- 阿里云 DashScope ---
#OPENAI_API_KEY=sk-your-key
#OPENAI_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
#OPENAI_MODEL_NAME=qwen3-max

# --- vLLM ---
#OPENAI_API_KEY=EMPTY
#OPENAI_API_BASE=http://your-server:8000/v1
#OPENAI_MODEL_NAME=Qwen/Qwen3-32B
```

### 5.2 安装步骤

```bash
# 安装依赖
pip install -e ".[dev]"

# 配置环境变量
cp .env.example .env
# 编辑 .env 设置 LLM 后端

# 运行测试
pytest tests/ -v

# Web 模式运行
streamlit run research_topic_copilot/app.py

# CLI 模式运行
python -m research_topic_copilot.cli
# 或
research-copilot
```

### 5.3 部署注意事项

- `MemorySaver` 为纯内存存储，服务重启后会话数据丢失
- `graphviz` 证据链流程图需要系统级安装 Graphviz 二进制（dot 命令）
- LLM 超时默认 120 秒，可在 `.env` 中通过 `OPENAI_TIMEOUT` 调整
- Streamlit 默认端口 8501

---

## 六、测试体系

### 6.1 测试文件概览

| 文件 | 覆盖范围 | 测试数量 |
|------|----------|----------|
| `test_models.py` | 数据模型创建、验证、默认值、枚举值、权重 | 11 |
| `test_agents.py` | 关键词提取（8 个场景）、检索（5 个场景）、分析（2 个场景） | 15 |
| `test_graph.py` | 节点独立运行、路由逻辑、图构建 | 10 |
| `test_graph_runner.py` | GraphRunner 全流程、回溯、重置 | 10 |
| `test_charts.py` | 图表创建、空数据处理 | 5 |

### 6.2 测试策略

- **数据模型测试**：直接创建 Pydantic 实例，验证字段默认值和约束
- **Agent 测试**：使用 `unittest.mock.patch` mock LLM 响应，验证输入输出逻辑
- **工作流测试**：使用 mock 数据 + mock Agent 函数，验证状态流转和阶段推进
- **图表测试**：验证图表对象创建成功，空数据不报错

---

## 七、已知问题与后续规划

### 7.1 已知问题


#### Important（建议修复）

3. **全局 EventBus 线程安全隐患**：`events.py` 中的 `_active_bus` 全局变量在多用户并发时存在竞争条件。代码注释已标注此问题，推荐后续重构为参数传递。

4. **调试信息泄漏**：`app.py` 侧边栏显示 API 配置信息（含掩码后的 API Key），属于调试阶段遗留，生产环境应移除或改为条件展示。

5. **RecommendationWrapper 设计问题**：`convergence.py` 中的 `RecommendationWrapper` 作为中间包装类增加了不必要的间接层。Streamlit 前端设计文档（2026-04-03）已指出此问题。当前实现中此问题已被解决（Wrapper 是 Pydantic BaseModel），但设计上可以更优雅。

6. **模拟数据中的关键词匹配过于简单**：`mock_data.py` 的 `query_mock_papers` 使用纯子串匹配，无法处理语义相似但用词不同的情况。

#### Suggestions（改进建议）

7. **CLI 回溯功能不完整**：CLI 模式下回溯仅显示提示信息，无法真正恢复到之前阶段的状态。

8. **@tool 函数未实际使用**：四个 Agent 中都定义了 `@tool` 函数并导出为 `XXX_TOOLS` 列表，但当前工作流不使用 AgentExecutor 驱动。这些函数在代码注释中标注为"预留给未来"。

9. **LLM 单例缺少重置机制**：`llm.py` 中的 `_llm_instance` 单例一旦创建就不会被替换，配置变更后需要重启应用。

10. **app.py 中的 sys.path 操作**：`sys.path.insert(0, ...)` 是临时解决方案，正式安装后不需要此操作。

### 7.2 后续规划

#### 短期

- 修复 test_graph.py 和 test_graph_runner.py 的导入错误，使测试套件可正常运行
- 移除或条件化 app.py 中的调试信息
- 接入真实学术 API（Semantic Scholar API、arXiv API、PubMed E-utilities）
- 优化关键词提取算法（引入 embedding 相似度匹配）

#### 中期

- 文献聚类预处理：先用 embedding 模型向量化，通过 K-Means/HDBSCAN 初步聚类，LLM 只负责精炼
- 持久化 checkpoint（替换 MemorySaver 为 SqliteSaver 或 PostgreSQL）
- 消除全局可变状态（`_active_bus`、`_llm_instance`），支持多用户并发
- 流式 LLM 输出展示（拆分为文字展示 + 结构化输出两次调用）

#### 长期

- 多用户并发支持（消除所有全局可变状态）
- 证据链 graphviz 流程图可视化（需系统级安装）
- 用户反馈驱动的自适应选题优化
- 支持多语言论文检索（跨语言迁移）
- 接入更多学术数据源（DBLP、Google Scholar 等）

---

## 八、设计决策记录

| 决策 | 选择 | 替代方案 | 原因 |
|------|------|----------|------|
| 工作流编排 | GraphRunner 直接调用 | LangGraph StateGraph 多节点 | Streamlit rerun 与 LangGraph interrupt 不兼容 |
| 图结构 | 最小化空壳图（仅 checkpoint） | 完整四节点图 | 减少复杂度，实际路由由 GraphRunner 控制 |
| LLM 输出 | with_structured_output | 流式文字 + 后解析 | 保证输出结构稳定，前端展示更可控 |
| 学术 API | 模拟数据 | 真实 API | 架构验证阶段，不依赖外部服务 |
| 事件系统 | EventBus 全局变量 + LangChain 回调 | 无事件系统 | 支持推理过程可视化 |
| 前端框架 | Streamlit | Flask / FastAPI + React | 快速原型，Python 生态 |
| 配置管理 | pydantic-settings | os.environ / python-dotenv | 类型安全，自动验证 |

---

## 九、接口清单

### 9.1 对外接口（入口点）

| 入口 | 命令 | 说明 |
|------|------|------|
| Web 模式 | `streamlit run research_topic_copilot/app.py` | 浏览器访问 localhost:8501 |
| CLI 模式 | `python -m research_topic_copilot.cli` 或 `research-copilot` | 终端交互 |

### 9.2 内部关键接口

| 接口 | 位置 | 签名 | 说明 |
|------|------|------|------|
| `extract_keywords` | `agents/retrieval.py` | `(user_input: str) -> list[str]` | 关键词提取 |
| `run_retrieval` | `agents/retrieval.py` | `(user_input: str) -> LiteratureSet` | 执行检索 |
| `run_analysis` | `agents/analysis.py` | `(lit_set: LiteratureSet) -> DirectionTree` | 执行分析 |
| `run_comparison` | `agents/comparison.py` | `(direction_tree: DirectionTree) -> ComparisonMatrix` | 执行比较 |
| `run_convergence` | `agents/convergence.py` | `(matrix, user_feedback, top_k) -> list[TopicRecommendation]` | 执行收敛 |
| `GraphRunner.run_xxx` | `graph_runner.py` | 各方法见 3.6 节 | 工作流编排 |
| `GraphRunner.rollback_to` | `graph_runner.py` | `(target_stage: str) -> None` | 回溯到指定阶段 |
| `build_graph` | `graph.py` | `() -> CompiledStateGraph` | 构建图实例 |
| `clear_from_stage` | `graph.py` | `(state, stage) -> dict` | 清除阶段数据 |

### 9.3 UI 组件接口

| 函数 | 返回值 | 说明 |
|------|--------|------|
| `render_sidebar(runner)` | `str \| None` | 侧边栏，返回动作 |
| `render_retrieval(runner)` | `str` | 检索 UI，返回动作 |
| `render_analysis(runner)` | `str` | 分析 UI，返回动作 |
| `render_comparison(runner)` | `str` | 比较 UI，返回动作 |
| `render_convergence(runner)` | `str \| None` | 收敛 UI，返回动作 |
| `render_reasoning_panel(bus)` | `None` | 推理过程面板 |

---

## 附录 A：来源分级权重

| 级别 | 权重 | 说明 |
|------|------|------|
| A | 1.0 | 顶级期刊/会议（Nature, Science, NeurIPS 等） |
| B | 0.7 | 知名期刊/会议（各领域 Q1 期刊等） |
| C | 0.4 | 预印本/一般来源（arXiv 等） |

## 附录 B：模拟数据领域覆盖

模拟数据（24 篇论文）覆盖以下研究领域：

| 领域 | 论文数 | 来源分布 |
|------|--------|----------|
| 大模型与医疗诊断 | 5 | pubmed(A), arxiv(B), semantic_scholar(A) |
| 罕见病研究 | 2 | pubmed(A), arxiv(C) |
| 医疗 AI 可解释性 | 2 | pubmed(A), semantic_scholar(B) |
| 多模态学习 | 2 | arxiv(B), semantic_scholar(A) |
| 少样本学习/微调 | 3 | arxiv(B), pubmed(A/B) |
| 知识蒸馏/图谱 | 3 | semantic_scholar(A/B), arxiv(B) |
| 联邦学习/隐私保护 | 3 | semantic_scholar(A/B), arxiv(C) |
| 推荐系统/社交网络 | 2 | semantic_scholar(B), pubmed(B) |
| 其他（量子计算/区块链等） | 2 | arxiv(C/B) |
