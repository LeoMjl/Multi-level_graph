# Reproduction guide

[TaskGraph](../README.md) · [Results](results.md) · [简体中文](../README.zh-CN.md)

## Choose a starting point

| Goal | Command or guide | Resources |
| --- | --- | --- |
| Trace a dependency | `python examples/trace_memory.py` | Python standard library |
| Run local checks | [Test commands](#local-checks) | Python dependencies and tokenizer data |
| Execute tools | [StableToolBench](../M3/README.md) | Official tools, model service, local tokenizer and evaluator |
| Generate a novel | [Long-form writing](../M5/README.md) | Windows isolation setup, Codex CLI, embedding backend and a separate run directory per generation |
| Answer questions | [LongMemEval-V2-Text](../M1/README.md) | Prepared histories, local English BGE encoder and DashScope reader |
| Summarize conversations | [LoCoMo](../M2/README.md) | Prepared conversations, DeepSeek reader and judge |

## Environment

Run the setup commands from the repository root. Each experiment provides its own `mlg` package. Start a separate Python process for each experiment so its imports resolve to the intended implementation.

```sh
python -m pip install -r requirements.txt
python -m pip install pytest
```

Use the task guides to configure data, local model directories and services. Store credentials in environment variables. Live model requests incur provider charges.

| Task | Configuration |
| --- | --- |
| StableToolBench | Set `TOKENIZER_DIR` to the tokenizer used by the server. Set `BASE_URL`, `MODEL` and `MODEL_API_KEY` for the inference service. |
| Long-form writing | Use `DASHSCOPE_API_KEY` for DashScope embeddings or `OPENROUTER_API_KEY` for OpenRouter. The B3 baseline reads a local Chinese embedding model. |
| LongMemEval-V2-Text | Set `WORKFLOW_ENCODER` to the local encoder directory and `DASHSCOPE_API_KEY` for the reader. |
| LoCoMo | Set `DEEPSEEK_API_KEY` for the model profiles in [the configuration file](../M2/model_config.example.json). |

### MAGMA baseline

Run these additional commands from the repository root to install the [MAGMA adapter](../baselines/magma/adapter.py) dependencies and fetch the upstream source for the two offline tasks.

```sh
python -m pip install -r baselines/magma/requirements.txt
python -m baselines.magma.setup
```

## Local checks

Run the commands below in PowerShell from the repository root. The checks use local fixtures and cached tokenizer data. They make no model calls. The LoCoMo transcript test reads `M2/data/processed/m2/episodes.jsonl` after [dataset preparation](../M2/README.md). Without this file, the test runner marks that check as skipped.

```powershell
$originalPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = (Resolve-Path M1/src).Path
    python -m pytest -q M1/scripts/test_transitions.py
    $env:PYTHONPATH = (Resolve-Path M2/src).Path
    python -m pytest -q M2/tests
    $env:PYTHONPATH = (Resolve-Path M3/src).Path
    python -m pytest -q M3/tests
    $env:PYTHONPATH = (Resolve-Path M5/methods/TaskGraph/src).Path
    python M5/tests/test_taskgraph.py
    $env:PYTHONPATH = (Resolve-Path M5/methods/B0/src).Path
    python -m pytest -q M5/tests/test_baseline_protocol.py M5/tests/test_baseline_runtime.py M5/tests/test_literal_tokenization_b1.py M5/tests/test_codex_history_profile.py
} finally {
    $env:PYTHONPATH = $originalPath
}
```

## Inspect the outputs

- **Tool use.** Inspect `query_budget` for business calls, separate `Finish` calls, token usage and the budget stop reason. The [runner](../M3/scripts/run_toolbench.sh) accepts a distinct `OUTPUT_ROOT` for each budget or ablation.
- **Writing.** Keep the chapter text, inputs, call receipts and checkpoints together. The [review protocol](../M5/evaluation/protocol.md) defines the evaluation material. Resume only with matching settings and source fingerprints.
- **History QA.** Each split has a manifest, prompts, calls, answers and a summary. Use the [audit script](../M1/scripts/audit_transition_flash.py) to compare saved answers against the official evaluator.
- **Summarization.** Keep `predictions.jsonl` and `metrics.jsonl` in the same run directory. The [audit script](../M2/scripts/check_fact_p.py) uses those files and the prepared episodes to recompute quality and generation costs.
