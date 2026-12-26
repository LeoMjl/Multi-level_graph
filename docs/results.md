# Experimental results

[TaskGraph](../README.md) · [Setup and checks](running.md) · [简体中文](../README.zh-CN.md)

The tables report the manuscript experiments. Token counts cover different operations in each task. Compare costs within a table.

## StableToolBench

[Run guide](../M3/README.md) · [Budget accounting](../M3/src/mlg/stabletoolbench/budget.py) · [Evaluation](../M3/scripts/evaluate_official.sh)

The agent answers 291 solvable queries across three subsets. Each query allows 50 business-tool requests, including failed calls and retries. The evaluator scores the final answer separately from the trajectory. Macro scores weight the three subsets equally.

| Backbone | Method | Solvable pass rate | Solvable win rate | Final-answer correctness |
| --- | --- | ---: | ---: | ---: |
| Qwen3-14B-AWQ | CoT@1 | 28.03% | — | 24.34% |
| Qwen3-14B-AWQ | DFS-w2 | 32.65% | 62.78% | 26.66% |
| Qwen3-14B-AWQ | **TaskGraph** | **40.26%** | **71.40%** | **41.63%** |
| DeepSeek-V4-Flash | DFS-w2 | 42.86% | 80.14% | 46.78% |
| DeepSeek-V4-Flash | **TaskGraph** | **46.85%** | **85.09%** | **54.96%** |

There is no cumulative token cap in this table. Win rates use the Qwen CoT@1 trajectory as the reference. On Qwen, TaskGraph answered 48/106, 54/124 and 22/61 queries correctly. Pooling the queries gives 124/291 (42.61%). Averaging the three subset percentages gives 41.63%.

### Effect of the token budget

Each cell gives **macro final-answer correctness / mean tokens per query** on Qwen3-14B-AWQ. SamePlanner-HS uses the same planner and executor as TaskGraph and organizes memory as hierarchical summaries.

| Cumulative budget | DFS-w2 | SamePlanner-HS | TaskGraph |
| --- | ---: | ---: | ---: |
| 16k | **22.47%** / 13.60k | 21.61% / 14.40k | 20.48% / 13.60k |
| 32k | 24.99% / 21.00k | 30.54% / 22.60k | **33.43%** / 21.10k |
| 64k | 26.39% / 25.90k | 35.60% / 35.40k | **39.65%** / 33.20k |
| Uncapped | 26.66% / 27.67k | 36.76% / 43.30k | **41.63%** / 41.11k |

## Long-form generation

[Run guide](../M5/README.md) · [Story bible](../M5/story_bible.md) · [Review protocol](../M5/evaluation/protocol.md)

The agent reads an eight-volume outline and generates a 320-chapter Chinese novel in sequence. Each method completes three independent runs on the same story. The table gives means and sample standard deviations across runs.

| Measure | Hierarchical summary (B4) | TaskGraph |
| --- | ---: | ---: |
| Complete resolution with supporting evidence | 10 ± 0% | 20 ± 10% |
| Traceable partial advancement | 20 ± 0% | 60 ± 10% |
| Hook-aware progress | 30 ± 0% | **80 ± 0%** |
| Plot coherence, out of 5 | 3.19 ± 0.06 | **4.41 ± 0.07** |
| Total tokens, millions | 8.163 ± 0.255 | 10.162 ± 0.256 |
| Tokens per hook advanced, millions | 2.721 ± 0.085 | 1.270 ± 0.032 |

Human reviewers assessed ten hooks within their designated payoff windows. Hook-aware progress counts both complete resolution and traceable partial advancement. TaskGraph advanced eight hooks per run and B4 advanced three. Plot coherence uses 32 fixed pairs of adjacent chapters from chapters 50–113. Costs include both writing and memory maintenance.

## LongMemEval-V2-Text

[Run guide](../M1/README.md) · [Reader](../M1/scripts/run_transition_flash.py) · [Answer audit](../M1/scripts/audit_transition_flash.py)

Each cell reports correct answers over questions. TaskGraph uses frozen interaction histories. Its token count includes answer generation and retries after empty responses. Graph construction and local retrieval are excluded.

| Method | Static | Dynamic | Procedure | Overall | Tokens / question |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TaskGraph** | **92/134** | **51/86** | 67/74 | **210/294** | 12,719 |
| Atomic RAG | 30/134 | 43/86 | 42/74 | 115/294 | 20,221 |
| AgentRunbook | 0/134 | 18/86 | **74/74** | 92/294 | 130,122 |
| Bounded context | 67/134 | 18/86 | 0/74 | 85/294 | 786,781 |
| Query-to-slice RAG | 37/134 | 43/86 | 0/74 | 80/294 | 105,431 |
| No retrieval | 0/134 | 0/86 | 0/74 | 0/294 | 552 |

TaskGraph answered 119 of 153 Web questions and 91 of 141 Enterprise questions correctly.

## LoCoMo

[Run guide](../M2/README.md) · [Speaker timeline](../M2/src/mlg/methods/locomo_taskgraph.py) · [Baseline data](../M2/scripts/locomo_baselines.csv)

Each of ten conversations supplies two speaker targets. The table averages scores over the 20 targets. ROUGE and FActScore use a 0–100 scale. Tokens cover summary generation inputs and outputs. Graph construction, retrieval, embeddings and judging are counted separately.

| Method | R-1 | R-2 | R-L | FAct-P | FAct-R | FAct-F1 | Tokens / target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **TaskGraph** | **38.92** | **18.74** | **36.50** | **82.94** | **58.48** | **67.38** | **2,144** |
| Base (4K) | 16.99 | 5.13 | 15.94 | 71.77 | 9.24 | 15.25 | 3,494 |
| Long context | 38.31 | 14.79 | 35.21 | 82.24 | 52.06 | 60.85 | 37,286 |
| Incremental | 15.72 | 3.52 | 14.77 | 36.67 | 4.60 | 7.71 | 45,575 |
| MAGMA (adapted) | 23.89 | 6.86 | 21.95 | 36.31 | 10.29 | 15.50 | 2,939 |
