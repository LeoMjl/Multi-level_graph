<p align="center">
  <img src="docs/assets/taskgraph.png" alt="TaskGraph" width="104">
</p>

<h1 align="center">TaskGraph</h1>
<p align="center"><strong>面向长程任务的动态分层记忆机制</strong></p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#工作原理">工作原理</a> ·
  <a href="#快速上手">快速上手</a> ·
  <a href="#实验结果">实验结果</a> ·
  <a href="docs/running.md">复现指南</a> ·
  <a href="prompts/taskgraph_agent_prompts.json">提示词</a> ·
  <a href="#引用">引用</a>
</p>

**TaskGraph 围绕任务进度组织智能体的记忆。** 一张图同时记录任务计划、已完成步骤的结果和下一步需要的证据。每执行完一步，智能体就把新的观察写回图中，供后续步骤调用。

## 工作原理

![智能体从行程中读取目的地，将巴黎写入城市记录，再沿依赖边把这条记录传递给天气查询步骤。](docs/assets/memory-trace.zh-CN.svg)

TaskGraph 用四个层级表示任务目标、阶段、步骤和原子记录。**包含边**连接上下层节点，**主线边**标明同层节点的先后顺序，**依赖边**从信息来源指向使用它的步骤。

1. **展开当前阶段。** 智能体根据已经获得的结果，规划接下来要执行的步骤。
2. **选择依赖。** 系统根据结构邻近性、语义相似度和活跃度召回候选记录，智能体从中选出当前步骤需要的证据。
3. **执行并更新。** TaskGraph 在上下文预算内组织证据，执行后把结果写回图中，同时保留更新值的来源。

[提示词模板](prompts/taskgraph_agent_prompts.json)列出了任务规划、依赖选择、步骤执行和状态更新所需的输入及结构化输出格式。

## 快速上手

在仓库根目录运行下面的示例。它使用工具智能体的图结构与调度器，通过一条简单规则从本地行程中选取目的地。整个过程只需 Python 标准库。

```sh
python examples/trace_memory.py
```

```text
1. Read itinerary -> Destination is Paris.
2. Write state -> city = Paris
3. Check weather <- city = Paris
```

运行 `python examples/trace_memory.py --city Lisbon`，把目的地改成里斯本。[示例程序](examples/trace_memory.py)会检查天气查询选中的城市是否仍能追溯到原始工具返回值。

## 实验结果

下表列出论文报告的主要结果。点击实验名称可查看对应的运行说明。

| 实验 | 指标 | TaskGraph | 对照方法 |
| --- | --- | ---: | --- |
| [StableToolBench](M3/README.md) | 最终答案正确率（宏平均） | **41.63%** | 26.66% · DFS-w2 |
| [320 章长篇生成](M5/README.md) | 伏笔推进率（HAP） | **80%** | 30% · 分层摘要 |
| [LongMemEval-V2-Text](M1/README.md) | 问答正确数 | **210/294** | 115/294 · Atomic RAG |
| [LoCoMo](M2/README.md) | FActScore F1 | **67.38** | 60.85 · 长上下文 |

在 StableToolBench 上，使用 Qwen3-14B-AWQ 且不限制累计 token 用量时，TaskGraph 的宏平均最终答案正确率比 DFS-w2 高 **14.97 个百分点**，token 用量为后者的 1.49 倍。累计预算为 16k 时，DFS-w2 的正确率更高。[查看预算对照与各项实验结果](docs/results.md)。

## 复现实验

先阅读[环境配置与本地测试指南](docs/running.md)。两项在线任务在智能体执行过程中持续更新记忆。两项离线任务先根据可见历史记录构图，冻结后再回答问题或生成摘要。

| 任务 | 工作目录 | 运行入口 | 核心实现 |
| --- | --- | --- | --- |
| 工具调用 | `M3/` | [运行脚本](M3/scripts/run_toolbench.sh) | [任务调度](M3/src/mlg/stabletoolbench/progressive_graph.py) · [依赖选择](M3/src/mlg/stabletoolbench/dependency_builder.py) |
| 长篇写作 | `M5/` | [生成脚本](M5/methods/TaskGraph/run.py) | [章节记忆](M5/methods/TaskGraph/src/mlg/m5/taskgraph_novel.py) · [上下文构建](M5/methods/TaskGraph/src/mlg/m5/taskgraph_prompt_projection.py) |
| 交互历史问答 | `M1/` | [问答脚本](M1/scripts/run_transition_flash.py) | [冻结图构建](M1/scripts/freeze_graphs.py) · [检索](M1/src/mlg/methods/paths.py) |
| 对话摘要 | `M2/` | [运行脚本](M2/run.py) | [说话人时间线](M2/src/mlg/methods/locomo_taskgraph.py) · [评分核对](M2/scripts/check_fact_p.py) |

## 引用

引用本仓库代码时，可使用 [CITATION.cff](CITATION.cff) 或下方的 BibTeX 条目。

```bibtex
@misc{taskgraph,
  author = {{TaskGraph contributors}},
  title  = {{TaskGraph}: Dynamic Hierarchical Memory for Long-Horizon Language Model Agents},
  url    = {https://github.com/LeoMjl/Multi-level_graph}
}
```
