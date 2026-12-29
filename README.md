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
  <a href="#run-the-experiments">Experiments</a> ·
  <a href="prompts/taskgraph_agent_prompts.json">Prompts</a> ·
  <a href="#citation">Citation</a>
</p>

**TaskGraph organizes agent memory around task progress.** A single graph connects the plan to the results of earlier actions. At each step, the agent selects the constraints, values and evidence it needs, then writes the outcome back to the graph.

Suppose an agent needs the weather at a traveler's destination. The itinerary says Paris. An amendment changes the destination to Lisbon. Both records match a search for “destination.” The weather lookup needs Lisbon, while an explanation of the itinerary change needs both records. TaskGraph keeps the scope, status and source of each value so the agent can choose the evidence that fits the step.

## How TaskGraph works

![TaskGraph overview. The scheduler selects a step, the agent builds its context from the four-level graph, and the result updates memory for the next step.](docs/assets/taskgraph-overview.png)

**Figure 1 · TaskGraph overview** · [Open full size](docs/assets/taskgraph-overview.png?raw=true)

Start in the middle with the highlighted stage **S2** and step **p4**. Blue arrows show execution order. Orange dashed arrows lead from the records that supply evidence to the step that uses them. The top row shows how the agent builds context and executes the step. The bottom row shows how the result feeds back into memory. Stage **S3** is still unexpanded.

### Four levels of memory

| Level | What it records | Travel example |
| --- | --- | --- |
| L1 · Goal | The outcome the user wants | Prepare for my trip |
| L2 · Stage | Work organized around a subgoal | Check the forecast at the destination |
| L3 · Step | An action the agent can schedule, execute and verify | Read the itinerary, then check the weather |
| L4 · Record | A value, constraint or piece of evidence with its source | `city = Paris` from the itinerary response |

Three types of directed edges answer different questions. **Inclusion** tells us which stage contains “Read itinerary.” The **mainline** tells us that “Check weather” follows it. A **dependency** points from the city record to the weather step, identifying the input that the step uses.

### From planning to execution

1. **Expand the active stage.** The tool agent starts with the goal, an ordered set of stages and known global constraints. When a stage becomes active, the agent plans its steps using the results available at that point. Later stages can therefore use information learned during execution.
2. **Select evidence for each step.** Three channels propose historical nodes. TaskGraph merges matches by node ID. The agent checks the content and provenance of each candidate against the step's requirements, then records the relation, rationale and evidence for each retained dependency.
3. **Check prerequisites.** The scheduler examines pending steps in mainline order. A step waits for an unfinished blocking prerequisite. A supporting observation can supply context without delaying execution.
4. **Assemble context and act.** The agent receives the goal, active stage, selected step, relevant state and prior results within a context budget. The executor exposes the tools assigned to that step. Records left out of the prompt remain available in the graph.
5. **Validate and write back.** The tool agent updates the step status and checks proposed values and evidence against the tool response. New state triggers another dependency selection for pending steps in the same stage. The scheduler advances when every step in the stage has finished or been dropped.

### How the three channels find candidates

| Channel | Retrieval signal | Example |
| --- | --- | --- |
| Structural | Shared scope and proximity in the task | The itinerary that the agent just read |
| Semantic | A match between the step and historical content | A destination mentioned much earlier |
| Activity | Current state and prior use | A city variable needed by several later steps |

One record can appear in several channels. In the amended itinerary example below, the weather step receives both cities as candidates. The local selector keeps only the active city and links it to the weather step. Following that link reveals the tool response that supplied the value.

<details>
<summary>Compare retrieval settings for tool use and long-form writing</summary>

| Setting | StableToolBench | Long-form writing |
| --- | --- | --- |
| Structural | Earlier records in the same L2 stage, identified by inclusion edges | Shared scope below the root within 12 chapters |
| Semantic | Union of dense and lexical top-K lists, each defaulting to 8 results | Up to 128 embedding matches with cosine similarity of at least 0.35, plus matching state keys |
| Activity | Top 100 by status, execution frequency and importance with a 40-turn half-life | Top 100 by unresolved status, reference frequency, importance and time decay with a 40-chapter half-life |
| Selection | The agent checks candidate IDs, provenance and evidence. | The agent reviews up to 192 ranked candidates before writing. |

See [tool candidates](M3/src/mlg/stabletoolbench/dependency_builder.py), [selection validation](M3/src/mlg/stabletoolbench/dependency_filter.py), [chapter ranking](M5/methods/TaskGraph/src/mlg/m5/taskgraph_dependency.py) and [writing settings](M5/methods/TaskGraph/src/mlg/m5/taskgraph_config.py).

</details>

The [prompt templates](prompts/taskgraph_agent_prompts.json) specify the inputs and structured outputs for planning, selection, execution and state updates.

## Quick start

Run the [example](examples/trace_memory.py) from the repository root with the Python standard library. It uses the StableToolBench agent's graph and scheduler. A local itinerary supplies the observation, and a simple rule selects the destination in place of a model call. The example stops at the input to the weather lookup.

### Read a destination

![The itinerary step records Paris as the city. A dependency carries that record into the weather step.](docs/assets/memory-trace.svg)

```sh
python examples/trace_memory.py
```

```text
1. Read itinerary -> Destination is Paris.
2. Write state -> city = Paris
3. Check weather <- city = Paris
```

### Change the destination during the same task

Add an amendment before the weather lookup. The two steps now write the same key, `city`, under the same stage.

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

The graph retains Paris as a historical record. A `state_refresh` edge links it to Lisbon. The pending weather step now has one city dependency, and its source is the amendment. A city recorded under a different stage would have a different scope.

<details>
<summary>Inspect the records behind the output</summary>

Set a breakpoint just before the final print in [the example](examples/trace_memory.py). These fields let you trace the decision from the response to the next action.

| Field | What to inspect |
| --- | --- |
| `task.state_update_trace` | Whether the observation supports the proposed key, value and scope |
| `task.l4_writeback_trace` | The new state node ID and the tool observation that supplied it |
| `task.dependency_trace[-1]` | The trigger, candidate IDs from each channel and IDs retained by the selector |
| `state.metadata["source_observation"]` | The ID of the observation that provided Lisbon |

The [dependency tests](M3/tests/test_progressive_dependencies.py) also exercise invalid selections, failed prerequisites and reselection after a state update.

</details>

## Results

The manuscript evaluates two uses of the same graph. **Online execution** tests how the agent uses earlier results while it acts. **Offline retrieval** tests how the agent reconstructs an answer or summary from a frozen history. The experiment names link to the run guides.

| Experiment | Measure | TaskGraph | Comparison |
| --- | --- | ---: | --- |
| [StableToolBench](M3/README.md) | Macro final-answer correctness | **41.63%** | 26.66% · DFS-w2 |
| [320-chapter generation](M5/README.md) | Hook-aware progress | **80%** | 30% · Hierarchical summary |
| [LongMemEval-V2-Text](M1/README.md) | Correct answers | **210/294** | 115/294 · Atomic RAG |
| [LoCoMo](M2/README.md) | FActScore F1 | **67.38** | 60.85 · Long context |

### What the comparisons measure

**Tool use.** On 291 StableToolBench queries, the evaluator scores final answers and gives the three subsets equal weight. With Qwen3-14B-AWQ and no cumulative token cap, TaskGraph gained **14.97 percentage points** over DFS-w2 and used 1.49 times as many tokens. At 16k, DFS-w2 scored 22.47% and TaskGraph scored 20.48%. Holding the planner and executor fixed, hierarchical summaries scored 36.76% against TaskGraph's 41.63% in the uncapped setting.

**Long-form writing.** An agent reads an eight-volume outline and generates 320 chapters in sequence. Human reviewers assess ten narrative hooks in their designated payoff windows. Hook-aware progress counts hooks that the story resolves or advances with traceable evidence. In each of three runs per method, TaskGraph advanced eight hooks and hierarchical summaries advanced three. Mean total usage, including memory maintenance, was 10.162 million and 8.163 million tokens respectively.

**Interaction history QA.** The 294 questions cover persistent facts, changing states and procedures. TaskGraph answered 92/134, 51/86 and 67/74 correctly in those groups. Atomic RAG had the highest baseline total at 115/294. AgentRunbook led the procedure group with 74/74.

**Dialogue summarization.** Each of ten LoCoMo conversations supplies two speaker targets. TaskGraph scored 82.94 in factual precision and 58.48 in recall. Its mean FActScore F1 was 67.38 across the 20 targets. Summary generation used 2,144 tokens per target, compared with 37,286 for long context. These counts cover generation inputs and outputs only.

See the [results tables](docs/results.md) for the two tool-use backbones, token budgets, per-run variation in writing quality, and all offline baselines.

## Run the experiments

### How each task maps to the graph

| Task | L1 · Goal | L2 · Stage | L3 · Step or event | L4 · Record |
| --- | --- | --- | --- | --- |
| StableToolBench | User query | Subgoal | Executable step | Tool observation, constraint or variable |
| Long-form writing | Book | Volume | Chapter and its summary | Story state carried across chapters |
| LongMemEval-V2-Text | Interaction memory | History retrieval | Trajectory | Ordered page state and action evidence |
| LoCoMo | Conversation memory | Speaker timeline | Event | Supporting utterance |

For tool use, the agent expands stages while it works. For writing, the outline fixes the chapter order. Before each chapter, the writer receives selected records from released history. Afterward, the agent records changes to the story state.

For history QA, the builder reads recorded interactions without evaluation questions, answers or evidence labels. Retrieval follows matching records back to their trajectories and neighboring states. For LoCoMo, both speakers share a graph. The reader chooses a speaker's timeline after construction and follows event links to the original turns.

### Entry points

Start with [environment setup and local checks](docs/running.md). Each task has its own Python package. Run each in a separate process from the directory below.

| Task | Run from | Entry point | Core implementation |
| --- | --- | --- | --- |
| Tool use | `M3/` | [Runner](M3/scripts/run_toolbench.sh) | [Scheduler](M3/src/mlg/stabletoolbench/progressive_graph.py) · [Dependency selection](M3/src/mlg/stabletoolbench/dependency_builder.py) |
| Long-form writing | `M5/` | [Writer](M5/methods/TaskGraph/run.py) | [Chapter memory](M5/methods/TaskGraph/src/mlg/m5/taskgraph_novel.py) · [Context assembly](M5/methods/TaskGraph/src/mlg/m5/taskgraph_prompt_projection.py) |
| Interaction history QA | `M1/` | [Reader](M1/scripts/run_transition_flash.py) | [Graph construction](M1/scripts/freeze_graphs.py) · [Model prompts](M1/prompts/) · [Retrieval](M1/src/mlg/methods/paths.py) |
| Dialogue summarization | `M2/` | [Runner](M2/run.py) | [Speaker timeline](M2/src/mlg/methods/locomo_taskgraph.py) · [Model prompts](M2/prompts/) · [Scoring](M2/scripts/check_fact_p.py) |

## Citation

Use [CITATION.cff](CITATION.cff) to cite the software, or copy the BibTeX entry below.

```bibtex
@misc{taskgraph,
  author = {{TaskGraph contributors}},
  title  = {{TaskGraph}: Dynamic Hierarchical Memory for Long-Horizon Language Model Agents},
  url    = {https://github.com/LeoMjl/Multi-level_graph}
}
```
