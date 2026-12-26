# Running the M5 Conditions

Each baseline directory defines its condition and chapter length limit. The five
baselines use the [shared runtime](shared/src/mlg/m5) for generation, validation and
checkpoint handling. TaskGraph maintains the graph in its own package.

| Method | Memory |
| --- | --- |
| B0 | Current chapter only |
| B1 | Recent chapters |
| B2 | Running summary |
| B3 | Flat vector retrieval |
| B4 | Hierarchical summary |
| TaskGraph | Selected dependencies and chapter state |

Run the following commands from the `M5` directory:

```powershell
python methods/B0/run.py run --run-dir methods/B0/run --chapter-end 320
python methods/B1/run.py run --run-dir methods/B1/run --chapter-end 320
python methods/B2/run.py run --run-dir methods/B2/run --chapter-end 320
python methods/B3/run.py run --run-dir methods/B3/run --chapter-end 320
python methods/B4/run.py run --run-dir methods/B4/run --chapter-end 320
python methods/TaskGraph/run.py run --run-dir methods/TaskGraph/run --chapter-end 320
```

Use `status` to inspect progress and `preflight` to check the runtime requirements.
Resume an interrupted TaskGraph run with:

```powershell
python methods/TaskGraph/run.py resume --run-dir methods/TaskGraph/run --chapter-end 320
```
