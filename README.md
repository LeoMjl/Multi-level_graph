<p align="center">
  <img src="docs/assets/taskgraph.png" alt="TaskGraph" width="104">
</p>

<h1 align="center">TaskGraph</h1>
<p align="center"><strong>Dynamic Hierarchical Memory for Long-Horizon Language Model Agents</strong></p>

<p align="center">
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="#how-taskgraph-works">Method</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/running.md">Reproduction guide</a> ·
  <a href="prompts/taskgraph_agent_prompts.json">Prompts</a> ·
  <a href="#citation">Citation</a>
</p>

**TaskGraph organizes agent memory around task progress.** A single graph tracks the plan, the results of earlier actions and the evidence needed for the next step. When a step finishes, the agent writes its observations back to the graph so later steps can use them.

## How TaskGraph works

![The itinerary step records Paris as the city. A dependency carries that record into the weather step.](docs/assets/memory-trace.svg)

The graph has four levels. **Inclusion** connects goals, stages, steps and atomic records. The **mainline** orders peers within each level. A **dependency** points from a source to the step that uses it.

1. **Expand the current stage.** The agent plans the next steps using the results it has observed so far.
2. **Select dependencies.** Structural proximity, semantic similarity and activity provide candidates. The agent selects the records needed for the current step.
3. **Execute and update.** TaskGraph assembles the selected evidence within the context budget. It records the result and links updated values to their sources.

The [prompt templates](prompts/taskgraph_agent_prompts.json) specify the inputs and structured outputs for planning, selection, execution and state updates.

## Quick start

Run this example from the repository root. It uses the same graph and scheduler as the StableToolBench agent. A local itinerary supplies the city, and a simple rule selects it for the weather query. All you need is the Python standard library.

```sh
python examples/trace_memory.py
```

```text
1. Read itinerary -> Destination is Paris.
2. Write state -> city = Paris
3. Check weather <- city = Paris
```

Try `python examples/trace_memory.py --city Lisbon` to change the observation. The [example](examples/trace_memory.py) checks that the city selected for the weather step still points to the original tool response.

## Results

The table reports measurements from the manuscript. Each experiment name links to its run guide.

| Experiment | Measure | TaskGraph | Comparison |
| --- | --- | ---: | --- |
| [StableToolBench](M3/README.md) | Macro final-answer correctness | **41.63%** | 26.66% · DFS-w2 |
| [320-chapter generation](M5/README.md) | Hook-aware progress | **80%** | 30% · Hierarchical summary |
| [LongMemEval-V2-Text](M1/README.md) | Correct answers | **210/294** | 115/294 · Atomic RAG |
| [LoCoMo](M2/README.md) | FActScore F1 | **67.38** | 60.85 · Long context |

On StableToolBench, TaskGraph gained **14.97 percentage points** over DFS-w2 with Qwen3-14B-AWQ and no cumulative token cap. It used 1.49 times as many tokens. With a 16k cap, DFS-w2 scored higher. [See the budget comparison and full results](docs/results.md).

## Run the experiments

Start with the [environment setup and local checks](docs/running.md). The two online tasks update memory as the agent acts. The offline evaluations build a graph from the observable history and freeze it before answering questions or generating summaries.

| Task | Run from | Entry point | Core implementation |
| --- | --- | --- | --- |
| Tool use | `M3/` | [Runner](M3/scripts/run_toolbench.sh) | [Scheduler](M3/src/mlg/stabletoolbench/progressive_graph.py) · [Dependency selection](M3/src/mlg/stabletoolbench/dependency_builder.py) |
| Long-form writing | `M5/` | [Writer](M5/methods/TaskGraph/run.py) | [Chapter memory](M5/methods/TaskGraph/src/mlg/m5/taskgraph_novel.py) · [Context assembly](M5/methods/TaskGraph/src/mlg/m5/taskgraph_prompt_projection.py) |
| Interaction history QA | `M1/` | [Reader](M1/scripts/run_transition_flash.py) | [Graph construction](M1/scripts/freeze_graphs.py) · [Retrieval](M1/src/mlg/methods/paths.py) |
| Dialogue summarization | `M2/` | [Runner](M2/run.py) | [Speaker timeline](M2/src/mlg/methods/locomo_taskgraph.py) · [Scoring](M2/scripts/check_fact_p.py) |

## Citation

Use [CITATION.cff](CITATION.cff) to cite the software, or copy the BibTeX entry below.

```bibtex
@misc{taskgraph,
  author = {{TaskGraph contributors}},
  title  = {{TaskGraph}: Dynamic Hierarchical Memory for Long-Horizon Language Model Agents},
  url    = {https://github.com/LeoMjl/Multi-level_graph}
}
```
