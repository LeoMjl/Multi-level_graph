# StableToolBench

Open PowerShell in the `M3` directory and install StableToolBench:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_dataset.ps1
```

In a Bash environment with Docker and GPU support, configure the model directories
and environment variables listed in the service script, then start the services:

```bash
bash scripts/start_official_services.sh
```

## Run the agents

Run from `M3`. Set `TOKENIZER_DIR` to the local tokenizer directory for the serving model.
Its chat template must match the server. For dense retrieval, point `M3_DENSE_ENCODER`
to a local BGE English model directory with the tokenizer and `model.safetensors`.
The encoder also accepts the `WORKFLOW_ENCODER` path used by M1.

```bash
export TOKENIZER_DIR="$PWD/models/${AGENT_MODEL:-Qwen3-14B-AWQ}"
export M3_DENSE_ENCODER="$PWD/models/bge-small-en-v1.5"
METHOD=ours SUBSET=all bash scripts/run_toolbench.sh
METHOD=cot SUBSET=all bash scripts/run_toolbench.sh
METHOD=dfs SUBSET=all bash scripts/run_toolbench.sh
```

## TaskGraph budgets and ablations

The executor counts each business-tool request before dispatch, including failures and retries.
It permits 50 requests per query and records `Finish` separately. The action memory limit
is 12,000 tokens. The entire request fits within 16,384 tokens, including the output reservation.
The graph renderer also limits the action context to 6,000 characters.

`TOKEN_BUDGET` sets the cumulative input and output allowance in tokens. Zero disables the
cumulative cap. `query_budget` records usage, tool counts and the stop reason. The CoT and
DFS commands invoke the upstream runners with their own stopping rules.

```bash
METHOD=ours TOKEN_BUDGET=32000 OUTPUT_ROOT=results/budget32 bash scripts/run_toolbench.sh
METHOD=ours ABLATION_MODE=only_semantic OUTPUT_ROOT=results/semantic bash scripts/run_toolbench.sh
```

| Control | Values for `ABLATION_MODE` |
| --- | --- |
| Full system | `full` |
| Execution and context | `static_l3`, `hard_dependency_only`, `no_structured_l4`, `flat_context` |
| Single channel | `only_structural`, `only_semantic`, `only_activity` |
| Two channels | `without_structural`, `without_semantic`, `without_activity` |

### SamePlanner-HS

Use `METHOD=sameplanner_hs` for the matched-planner control. It shares the
backbone, coarse planner, stage expansion, explicit prerequisites, tool router,
validator and executor with TaskGraph. A single model call updates the step,
stage and task summaries after each nonterminal business action. The summaries
carry prior evidence into stage expansion, validation, retries and the final
answer. The scheduler keeps the execution trace for auditing. The agent reads
no retrieved subgraph or structured state records.

Run all four budgets from `M3` with the serving model and tokenizer set as above.
Use a separate absolute output directory for each budget. Complete inference
before starting FAC evaluation, which stops the serving containers.

```bash
for budget in 16000 32000 64000 0; do
  METHOD=sameplanner_hs TOKEN_BUDGET="$budget" OUTPUT_ROOT="$PWD/results/hs/$budget" \
    bash scripts/run_toolbench.sh
done
for budget in 16000 32000 64000 0; do
  METHOD=sameplanner_hs OUTPUT_ROOT="$PWD/results/hs/$budget" API_POOL_FILE="" \
    bash scripts/evaluate_official.sh
done
```

The commands above score FAC on all three subsets. Each directory contains
`raw/sameplanner_hs`, `converted/sameplanner_hs`, the artifact audit and
`sameplanner_hs_summary.json`. In each raw result, `hierarchical_summaries`
records updates and their token use. These tokens are included in
`query_budget.tokens`. The artifact audit averages tokens, model calls,
business calls and execution time across queries, including budget stops.
To include SoPR, set `API_POOL_FILE` and `EVAL_MODEL`.
For SoWR, place the shared CoT reference under `converted/official_stabletoolbench_cot`
and score CoT with the same judge in each output directory first.
Set `SKIP_SOWR=1` for SoPR and FAC alone.

### Dependency selection

* **Structure.** Follow inclusion edges to collect earlier records belonging to the
  current L2 stage. Explicit plan prerequisites enter the candidate set separately.
* **Semantics.** Rank available history twice, by normalized BGE embeddings and by
  lexical term cosine. Merge both top-K lists by node ID. `M3_DENSE_TOP_K` and
  `M3_LEXICAL_TOP_K` each default to 8. Supplied `semantic_scores` replace only
  the dense scores. Runs with the semantic channel disabled skip the encoder.
* **Activity.** Rank up to 100 nodes by unresolved or active status, execution
  frequency and importance, with weights 0.45, 0.30 and 0.25. The score halves
  every 40 logical turns since creation or last use. Importance ranges from 1 to 5
  and defaults to 3. Only dependencies retained when a step starts execution
  receive a usage update.

The agent checks evidence and provenance in the merged set. The dependency trace
records the dense and lexical lists, channel membership and the final selection.

## Official evaluation

The SoPR and SoWR judge defaults to `gpt-5.6-sol`. Set `API_POOL_FILE` to a
StableToolBench API pool whose endpoint serves this model. The scripts pass
`EVAL_MODEL` to the official evaluator. FAC uses `stabletoolbench/Evaluator`.
Use a separate output root per judge to preserve existing scores. Without
an API pool the Bash launcher computes FAC only.

Score the CoT reference first. For SoPR the evaluator judges each retained
trajectory three times and averages the round scores. Solved, Unsure and
Unsolved receive 1, 0.5 and 0. For SoWR the launcher alternates the two
candidates between rounds and records the presentation order.

```bash
export EVAL_MODEL=gpt-5.6-sol
METHOD=cot bash scripts/evaluate_official.sh
METHOD=ours bash scripts/evaluate_official.sh
METHOD=dfs bash scripts/evaluate_official.sh
```

Set service endpoints, model directories, concurrency, sample ranges, and credentials
through the environment variables listed at the top of each script.
