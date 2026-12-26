# TaskGraph

TaskGraph organizes agent memory around a task, its stages, the steps in each stage, and the evidence available at each step. Directed dependency edges connect the sources an agent selects to the step that uses them.

| Experiment | Task | Entry point |
| --- | --- | --- |
| [M1 · LongMemEval-V2-Text](M1/README.md) | Answer questions from frozen interaction histories | `M1/scripts/run_transition_flash.py` |
| [M2 · LoCoMo](M2/README.md) | Summarize events for each speaker in a conversation | `M2/run.py` |
| [M3 · StableToolBench](M3/README.md) | Plan, execute and verify tool calls | `M3/scripts/run_toolbench.sh` |
| [M5 · Long-form generation](M5/README.md) | Generate 320 chapters from a fixed outline and maintain story state | `M5/methods/TaskGraph/run.py` |

## Setup

Install the shared dependencies from the repository root. Each experiment has its own Python package. Run its commands in a separate process from the directory specified in its guide.

```powershell
python -m pip install -r requirements.txt
```

The M1 and M2 guides cover data preparation, model credentials and scoring. Both experiments use the [MAGMA adapter](baselines/magma/adapter.py). To run that baseline, install its dependencies and fetch its source from the repository root.

```powershell
python -m pip install -r baselines/magma/requirements.txt
python -m baselines.magma.setup
```

M3 requires the StableToolBench environment and a local tokenizer. M5 uses a separate writer process and records each chapter's inputs, selected dependencies and state updates. Keep credentials in environment variables and use separate output directories for independent runs.

## Local checks

Run these commands from the repository root with the tokenizer data cached. The checks use local fixtures and make no model calls.

```powershell
python -m pip install pytest
$env:PYTHONPATH = (Resolve-Path M1/src).Path
python -m pytest -q M1/scripts/test_transitions.py
$env:PYTHONPATH = (Resolve-Path M2/src).Path
python -m pytest -q M2/tests
$env:PYTHONPATH = (Resolve-Path M3/src).Path
python -m pytest -q M3/tests
Remove-Item Env:PYTHONPATH
python M5/tests/test_taskgraph.py
python -m pytest -q M5/tests/test_baseline_protocol.py M5/tests/test_baseline_runtime.py M5/tests/test_literal_tokenization_b1.py M5/tests/test_codex_history_profile.py
```
