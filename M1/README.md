# LongMemEval-V2-Text

Run the following commands from `M1`. The graph builder reads ordered history turns and writes one graph per history. The routed reader validates the source history and graph counts before retrieving evidence for each question.

## Prepare histories and freeze the graphs

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python run.py fetch
python run.py prepare
python scripts/freeze_graphs.py
```

The graph builder writes to `results/dynamic_pair_luna/graphs`. It validates existing graphs on repeat runs. Keep each graph together with its metadata file.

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
