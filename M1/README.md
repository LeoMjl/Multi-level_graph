# LongMemEval-V2-Text

Run the commands from `M1`. DeepSeek V4 Flash extracts ordered trajectories, state summaries and source evidence from the visible history using the [system prompt](prompts/LongMemEval-system.txt) and [user prompt](prompts/LongMemEval-user.txt). The builder checks state coverage and order, links the returned records to their source turns and freezes one graph per history. Evaluation questions and answers are excluded from graph construction.

## Prepare histories and freeze the graphs

Set `OPENROUTER_API_KEY` for graph extraction. The `--generate` option sends history batches to DeepSeek V4 Flash through OpenRouter and incurs provider charges.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python run.py fetch
python run.py prepare
python scripts/freeze_graphs.py --generate
```

The builder stores model responses in `results/longmemeval/calls` and graph files with their manifests in `results/longmemeval/graphs`. Run `python scripts/freeze_graphs.py` without `--generate` to validate existing graphs or assemble them from cached model responses offline. Missing model responses stop the offline build. Keep each graph together with its manifest.

## Run the reader

Set `WORKFLOW_ENCODER` to the local English BGE small model directory used by the workflow retriever. Set `DASHSCOPE_API_KEY` for live requests. The following command builds prompts for all three splits, requests answers and scores the responses. Model requests incur provider charges.

```powershell
python scripts/run_transition_flash.py results/routed dynamic static procedure --routed --thinking --recover
```

Use `--prepare-only` to build prompts locally. The reader routes by question text. When reasoning exhausts the output limit and returns an empty answer, recovery makes one direct request. Accounting includes both requests.

## Score saved answers

```powershell
python scripts/run_transition_flash.py results/routed dynamic static procedure --routed --thinking --recover --offline
python scripts/audit_transition_flash.py results/routed/dynamic results/routed/static results/routed/procedure
```

The audit checks each answer against the official evaluator and the corresponding raw question. The general experiment runner exposes the methods and model profile options through `python run.py run --help`.
