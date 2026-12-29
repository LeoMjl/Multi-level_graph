<p align="center">
  <img src="docs/assets/taskgraph.png" alt="TaskGraph" width="104">
</p>

<h1 align="center">TaskGraph</h1>
<p align="center"><strong>面向长程任务的语言模型智能体记忆框架</strong></p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#工作原理">工作原理</a> ·
  <a href="#快速上手">快速上手</a> ·
  <a href="#实验结果">实验结果</a> ·
  <a href="#复现实验">复现实验</a> ·
  <a href="prompts/taskgraph_agent_prompts.json">提示词</a> ·
  <a href="#引用">引用</a>
</p>

**TaskGraph 围绕任务进度组织智能体的记忆。** 它用一张动态分层图记录任务计划、执行结果和两者之间的依赖。每到一个新步骤，智能体沿图查找执行所需的约束、变量和证据，再将执行结果写回图中。

假设智能体要查询出行目的地的天气。最初的行程写着巴黎，随后收到的改签通知把目的地改成了里斯本。两条记录都与“目的地”相关，但它们回答的是不同的问题。查询天气时要用里斯本，解释行程变化时则需要两条记录。TaskGraph 通过记录的作用域、状态和来源区分这两种用途。

## 工作原理

![TaskGraph 整体框架。调度器选择当前步骤，智能体依据四层记忆图构建上下文，执行后把结果写回图中，供后续步骤使用。](docs/assets/taskgraph-overview.png)

**图 1 · TaskGraph 整体框架**　[查看高清原图](docs/assets/taskgraph-overview.png?raw=true)

从图中部高亮的阶段 **S2** 和当前步骤 **p4** 看起。蓝色实线箭头表示执行顺序，橙色虚线箭头从证据来源指向使用它的步骤。上方展示智能体如何构建上下文并执行当前步骤，下方展示执行结果如何写回记忆图。此时，后续阶段 **S3** 尚未展开。

### 四个层级如何表示任务

| 层级 | 记录的内容 | 出行示例 |
| --- | --- | --- |
| L1 · 目标 | 整个任务要达成的结果 | 为出行做准备 |
| L2 · 阶段 | 围绕一个子目标组织的工作 | 查看目的地天气预报 |
| L3 · 步骤 | 可以调度、执行和验证的动作 | 读取行程，随后查询天气 |
| L4 · 原子记录 | 带有来源的变量、约束或证据 | 从行程返回值中提取的 `city = Paris` |

图中有三类有向边。**包含边**表示归属，例如“读取行程”属于“查看目的地天气预报”阶段。**主线边**表示先后顺序，从“读取行程”指向“查询天气”。**依赖边**表示信息流，从 `city = Paris` 指向使用它的天气查询步骤。主线说明下一步做什么，依赖说明这一步需要什么。

### 智能体如何从计划走到执行

1. **先规划阶段，再展开步骤。** 工具智能体先建立任务目标、阶段顺序和已知的全局约束。调度器激活某个阶段后，智能体结合此前的执行结果生成这个阶段的步骤。后续阶段可以依据新获得的信息制定计划。
2. **为待执行步骤选择证据。** 三个通道分别召回候选节点，系统按节点 ID 合并去重。智能体对照当前步骤的要求检查候选内容和来源，决定保留哪些依赖。每条选中的依赖都记录关系类型、选择理由和支持证据。
3. **检查前置条件。** 调度器按主线检查待执行步骤。必须完成的前置步骤尚未完成时，依赖它的步骤需要等待。作为参考的证据可以进入上下文，无需额外等待。
4. **组装上下文并执行。** 系统围绕选中的步骤组织任务目标、所属阶段、相关状态和历史结果。工具智能体只看到分配给该步骤的工具。上下文预算限制本次送入模型的信息量，完整记录留在图中，供后续步骤再次检索。
5. **验证并写回。** 工具返回结果后，系统更新步骤状态，核对提取值与证据能否在原始返回中找到。写入新状态后，同一阶段内尚未执行的步骤重新选择依赖。当前阶段的步骤全部完成或取消后，调度器推进到下一阶段。

### 三个通道各自找什么

| 召回通道 | 选择依据 | 例子 |
| --- | --- | --- |
| 结构 | 节点的层级路径与局部位置 | 刚刚读取的行程记录 |
| 语义 | 当前步骤与历史内容的匹配程度 | 较早记录的目的地名称 |
| 活跃度 | 状态是否仍在使用、历史引用情况等 | 后续多个步骤都要使用的城市变量 |

一条记录可以同时命中多个通道。以天气查询为例，巴黎和里斯本都可以进入候选集。下面的本地示例只选择当前生效的城市，读者可以从查询步骤沿依赖边追溯到相应的工具返回。

<details>
<summary>查看工具调用与长篇写作的召回参数</summary>

| 设置 | StableToolBench | 长篇写作 |
| --- | --- | --- |
| 结构 | 沿包含边召回当前 L2 阶段内已产生的记录 | 共享非根作用域，章节距离至多为 12 |
| 语义 | 稠密向量和词法检索分别取前 K 项，再合并去重，默认各取 8 项 | 向量余弦相似度至少为 0.35，取前 128 条，并纳入状态键匹配的记录 |
| 活跃度 | 按状态、执行时的使用次数、重要性和时间衰减取前 100 项，半衰期为 40 个逻辑轮次 | 结合未解决状态、引用频率、重要性和时间衰减，取前 100 条，半衰期为 40 章 |
| 筛选 | 智能体核对候选节点、来源和证据 | 合并排序后，写作前最多评审 192 个候选节点 |

实现入口包括[工具候选构建](M3/src/mlg/stabletoolbench/dependency_builder.py)、[依赖校验](M3/src/mlg/stabletoolbench/dependency_filter.py)、[章节候选排序](M5/methods/TaskGraph/src/mlg/m5/taskgraph_dependency.py)和[写作参数](M5/methods/TaskGraph/src/mlg/m5/taskgraph_config.py)。

</details>

[提示词模板](prompts/taskgraph_agent_prompts.json)列出了任务规划、依赖选择、步骤执行和状态更新所需的输入及结构化输出格式。

## 快速上手

在仓库根目录运行[示例程序](examples/trace_memory.py)，只需 Python 标准库。示例使用 StableToolBench 智能体的图结构和调度器，以本地行程作为工具返回值，用一条简单规则代替模型选择目的地。程序执行到天气查询取得输入参数为止，不访问外部天气服务。

### 从行程读取目的地

![智能体从行程中读取目的地，将巴黎写入城市记录，再沿依赖边把这条记录传递给天气查询步骤。](docs/assets/memory-trace.zh-CN.svg)

```sh
python examples/trace_memory.py
```

```text
1. Read itinerary -> Destination is Paris.
2. Write state -> city = Paris
3. Check weather <- city = Paris
```

### 在同一轮任务中变更目的地

在查询天气之前插入一次改签。读取行程和读取改签通知是两个不同的步骤，它们都在同一阶段下写入 `city` 这个变量。

```sh
python examples/trace_memory.py --city Paris --update-city Lisbon
```

```text
1. Read itinerary -> Destination is Paris.
2. Write state -> city = Paris
3. Read amendment -> Destination is Lisbon.
4. Refresh state -> Paris (Done), Lisbon (Active)
5. Check weather <- city = Lisbon
```

巴黎作为历史记录保留在图中，系统用一条 `state_refresh` 边将它连接到里斯本。待执行的天气查询只保留一条城市依赖，并且新值的来源指向改签通知。若另一个阶段也记录了名为 `city` 的变量，它有自己的作用域，这次改签不会覆盖它。

<details>
<summary>如何查看这次更新留下的记录</summary>

在[示例程序](examples/trace_memory.py)最后一条打印语句前设置断点，可以按以下顺序检查从工具返回到下一步执行的全过程。

| 字段 | 可以核对的内容 |
| --- | --- |
| `task.state_update_trace` | 系统是否接受了提取出的键、值和作用域 |
| `task.l4_writeback_trace` | 新状态节点的 ID 和对应的工具返回记录 |
| `task.dependency_trace[-1]` | 本次重新选择的触发原因、各通道召回的节点和最终保留的节点 |
| `state.metadata["source_observation"]` | 提供里斯本这一新值的原始记录 ID |

[依赖测试](M3/tests/test_progressive_dependencies.py)还覆盖了筛选结果无效、前置条件无法满足和状态更新后重新选择依赖等场景。

</details>

## 实验结果

论文从两个角度考察同一套图结构。**在线执行**考察智能体能否在任务推进过程中利用此前的结果。**离线检索**考察智能体能否从冻结的历史记录中还原答案或生成摘要。点击实验名称可查看运行说明。

| 实验 | 指标 | TaskGraph | 对照方法 |
| --- | --- | ---: | --- |
| [StableToolBench](M3/README.md) | 最终答案正确率（宏平均） | **41.63%** | 26.66% · DFS-w2 |
| [320 章长篇生成](M5/README.md) | 伏笔推进率（HAP） | **80%** | 30% · 分层摘要 |
| [LongMemEval-V2-Text](M1/README.md) | 问答正确数 | **210/294** | 115/294 · Atomic RAG |
| [LoCoMo](M2/README.md) | FActScore F1 | **67.38** | 60.85 · 长上下文 |

### 如何解读这四组结果

**工具调用。** StableToolBench 包含 291 道题，最终答案正确率对三个子集等权平均。使用 Qwen3-14B-AWQ 且不限制累计 token 用量时，TaskGraph 比 DFS-w2 高 **14.97 个百分点**，token 用量为后者的 1.49 倍。累计预算降到 16k 时，DFS-w2 的正确率为 22.47%，TaskGraph 为 20.48%。为了单独比较记忆组织方式，实验还固定了规划器和执行器。在不设累计上限时，分层摘要的正确率为 36.76%，TaskGraph 为 41.63%。

**长篇写作。** 智能体自动读取八卷大纲，按顺序生成 320 章中文小说。人工评审在预设的回收窗口内检查十条伏笔。完整回收或有历史证据支持的部分推进都计入伏笔推进率。每种方法独立生成三次，TaskGraph 每次推进八条伏笔，分层摘要每次推进三条。计入写作与记忆维护后，两种方法每次完整生成平均分别消耗 1,016.2 万和 816.3 万个 token。

**交互历史问答。** 294 道题分别考察持续有效的事实、随操作变化的状态和操作流程。TaskGraph 在三组中分别答对 92/134、51/86 和 67/74 题。按总答对数比较，基线中表现最好的是 Atomic RAG，共答对 115 题。单看流程题，AgentRunbook 答对了全部 74 题。

**对话摘要。** LoCoMo 的十段对话各有两位说话人，共生成 20 份个人事件摘要。TaskGraph 的事实精确率为 82.94，召回率为 58.48，逐份计算 FActScore F1 后取平均得到 67.38。只统计生成摘要时的输入与输出，TaskGraph 平均每份使用 2,144 个 token，长上下文方法使用 37,286 个。

[完整结果表](docs/results.md)列出了两种工具调用模型的表现、不同预算下的对照、长篇写作多次运行的波动，以及各项离线基线的成绩。

## 复现实验

### 同一套四层结构在不同任务中存什么

| 任务 | L1 · 目标 | L2 · 阶段 | L3 · 步骤或事件 | L4 · 原子记录 |
| --- | --- | --- | --- | --- |
| StableToolBench | 用户请求 | 子目标 | 可执行步骤 | 工具返回、约束或变量 |
| 长篇写作 | 整部小说 | 卷 | 章节及其摘要 | 跨章节延续的故事状态 |
| LongMemEval-V2-Text | 交互历史记忆 | 历史检索 | 一条任务轨迹 | 有序页面状态及操作证据 |
| LoCoMo | 对话记忆 | 说话人时间线 | 事件 | 支持事件的原始发言 |

工具调用与写作都会在执行过程中更新图。工具智能体根据执行进展逐步展开后续阶段。写作任务的章节顺序由大纲确定，写每章之前先从已经开放的历史中选取证据，写完后再记录故事状态的变化。

交互历史问答在构图时只读取历史交互，不读取评测问题、参考答案或证据标签。检索时，系统从匹配到的记录回到所属轨迹，沿主线查看相邻状态。LoCoMo 的两位说话人共享一张图，构图完成后再选择目标说话人的时间线，从事件追溯到原始发言。

### 运行入口

先阅读[环境配置与本地测试指南](docs/running.md)。每项任务拥有独立的 Python 包，请在下表指定的目录中用独立进程启动对应任务。

| 任务 | 工作目录 | 运行入口 | 核心实现 |
| --- | --- | --- | --- |
| 工具调用 | `M3/` | [运行脚本](M3/scripts/run_toolbench.sh) | [任务调度](M3/src/mlg/stabletoolbench/progressive_graph.py) · [依赖选择](M3/src/mlg/stabletoolbench/dependency_builder.py) |
| 长篇写作 | `M5/` | [生成脚本](M5/methods/TaskGraph/run.py) | [章节记忆](M5/methods/TaskGraph/src/mlg/m5/taskgraph_novel.py) · [上下文构建](M5/methods/TaskGraph/src/mlg/m5/taskgraph_prompt_projection.py) |
| 交互历史问答 | `M1/` | [问答脚本](M1/scripts/run_transition_flash.py) | [冻结图构建](M1/scripts/freeze_graphs.py) · [构图提示词](M1/prompts/) · [检索](M1/src/mlg/methods/paths.py) |
| 对话摘要 | `M2/` | [运行脚本](M2/run.py) | [说话人时间线](M2/src/mlg/methods/locomo_taskgraph.py) · [构图提示词](M2/prompts/) · [评分核对](M2/scripts/check_fact_p.py) |

## 引用

引用本仓库代码时，可使用 [CITATION.cff](CITATION.cff) 或下方的 BibTeX 条目。

```bibtex
@misc{taskgraph,
  author = {{TaskGraph contributors}},
  title  = {{TaskGraph}: Dynamic Hierarchical Memory for Long-Horizon Language Model Agents},
  url    = {https://github.com/LeoMjl/Multi-level_graph}
}
```
