# Long-form generation

The agent reads the released outline, selects evidence, writes a chapter and updates
story state. Each complete run covers 320 chapters. TaskGraph selects from the preceding
history with a 12-chapter structural window, a semantic top-128 pool and an activity
pool of 100. The judge receives at most 192 candidates. The writer receives complete
prose blocks in priority order within a 12,000-token memory budget.

Dense and lexical retrieval independently rank the same eligible history.
The dense list takes up to 64 cosine matches at or above 0.35. The lexical
list takes up to 64 matches by character bigram overlap, prioritizing exact
nonempty state keys. Lexical matches do not need to pass the cosine threshold.
The audit records both lists as `dense_topk` and `lexical_topk` and their
deduplicated union as `Cdep`. The union enters the three-channel ranking.

Install the dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

Enter the `M5` directory and configure isolation permissions for the Codex writer:

```powershell
Set-Location M5
powershell -ExecutionPolicy Bypass -File methods/TaskGraph/set_isolation_acl.ps1 -Action Apply
```

Use separate run directories for independent generations. The controller checks the
source fingerprint and run settings on resume. A different fingerprint requires a
fresh directory.

Run the six experimental conditions:

```powershell
python methods/B0/run.py run --run-dir methods/B0/run --chapter-end 320
python methods/B1/run.py run --run-dir methods/B1/run --chapter-end 320
python methods/B2/run.py run --run-dir methods/B2/run --chapter-end 320
python methods/B3/run.py run --run-dir methods/B3/run --chapter-end 320
python methods/B4/run.py run --run-dir methods/B4/run --chapter-end 320
python methods/TaskGraph/run.py run --run-dir methods/TaskGraph/run --chapter-end 320
```

Prepare a local Chinese embedding model before running B3. For TaskGraph, set
`DASHSCOPE_API_KEY` when using DashScope. To use OpenRouter, set
`OPENROUTER_API_KEY` and add `--embedding-provider openrouter` to the command.

Check run status:

```powershell
python methods/B0/run.py status --run-dir methods/B0/run
python methods/TaskGraph/run.py status --run-dir methods/TaskGraph/run
```

After all six conditions finish, prepare the review packets and aggregate the results:

```powershell
python evaluation/prepare_packets.py
python evaluation/aggregate_results.py
```
