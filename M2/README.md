# LoCoMo

Run the commands from `M2`. The evaluation covers 20 speaker targets from 10 conversations. TaskGraph builds a shared graph for each conversation before selecting the target speaker. The graph links events to the utterances that support them. DeepSeek V4 Flash reads the conversation using the [system prompt](prompts/LoCoMo-system.txt) and [user prompt](prompts/LoCoMo-user.txt).

## Prepare and run

Set `DEEPSEEK_API_KEY` for graph construction, summarization and judging. The model profiles in `model_config.example.json` specify the endpoints and credential variables. Live generation and judging incur provider charges.

```powershell
python run.py fetch
python run.py prepare
python run.py run --model-config model_config.example.json --model-profiles deepseek_v4_flash --judge-profile fixed_judge --methods ours_full --seeds 0 --run-dir results/locomo
```

The reader follows the speaker timeline and cites event IDs. The selection rule retains events supported by evidence in the opening quarter of a session or by the target speaker's first cited turn in the first half. The full timeline is eligible when no event meets either criterion across the conversation.

## Verify a complete run locally

```powershell
python scripts/check_fact_p.py results/locomo/metrics.jsonl
```

The check reconstructs the six quality metrics and mean reader token count from the saved predictions and judge traces. It compares each metric with the strongest value in [the baseline table](scripts/locomo_baselines.csv). Graph construction is counted once per conversation.
