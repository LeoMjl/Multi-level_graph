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
Its chat template must match the server. The following example uses the model directory
from the service launcher.

```bash
export TOKENIZER_DIR="$PWD/models/${AGENT_MODEL:-Qwen3-14B-AWQ}"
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

Hard plan dependencies remain in each channel comparison. The semantic channel uses
sparse term cosine by default. The candidate builder accepts external scores through
`semantic_scores`.

## Official evaluation

```bash
METHOD=ours bash scripts/evaluate_official.sh
METHOD=cot bash scripts/evaluate_official.sh
METHOD=dfs bash scripts/evaluate_official.sh
```

Set service endpoints, model directories, concurrency, sample ranges, and credentials
through the environment variables listed at the top of each script.
