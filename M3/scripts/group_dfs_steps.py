"""Group frozen DFS retained trajectories by business-tool call count."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


SUBSETS = {"G2_instruction": 106, "G2_category": 124, "G3_instruction": 61}
METHOD = "official_stabletoolbench_dfs"
SOURCE_BATCH = "m3_g23_deepseek_v4_flash_no_thinking_20260902"


def retained_calls(item: dict) -> dict:
    answer = item["answer"]
    if answer["method"] != "DFS_woFilter_w2":
        raise ValueError("Unexpected trajectory method")
    pending = answer["answer_details"]
    names, finish_count, node_count = [], 0, 0
    while pending:
        if len(pending) != 1:
            raise ValueError("Expected one frozen retained trajectory")
        node = pending[0]
        node_count += 1
        if node["role"] == "tool":
            name = node["message"]["name"]
            if name == "Finish":
                finish_count += 1
            else:
                names.append(name)
        pending = node.get("next", [])
    if node_count != answer["total_steps"]:
        raise ValueError("Retained node count differs from converted total_steps")
    available = {tool["function"]["name"] for tool in item["available_tools"]}
    return {
        "business_steps": len(names),
        "tool_names": names,
        "finish_calls": finish_count,
        "unregistered_tool_calls": [name for name in names if name not in available],
    }


def load_rows(source: Path) -> tuple[list[dict], dict]:
    checksums = {}
    for line in (source / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split(maxsplit=1)
        checksums[relative.removeprefix("./")] = digest
    rows, inputs = [], {}
    audit = json.loads((source / f"{METHOD}_artifact_audit.json").read_text())
    if not audit["complete"]:
        raise ValueError("Source artifact audit is incomplete")
    for subset, expected in SUBSETS.items():
        path = source / f"{subset}.json"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != checksums[f"converted/{METHOD}/{subset}.json"]:
            raise ValueError(f"Frozen source hash mismatch for {subset}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        official = json.loads((source / "official_ids" / path.name).read_text())
        if len(payload) != expected or set(payload) != set(map(str, official)):
            raise ValueError(f"Official query ID mismatch for {subset}")
        inputs[subset] = {"query_count": len(payload), "sha256": digest}
        for query_id, item in payload.items():
            rows.append({"subset": subset, "query_id": query_id, **retained_calls(item)})
    return rows, inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, inputs = load_rows(args.source)
    rows.sort(key=lambda row: (row["business_steps"], row["subset"], row["query_id"]))
    size = len(rows)
    ranks = [math.ceil(size * probability) for probability in (0.33, 0.67)]
    cuts = [rows[rank - 1]["business_steps"] for rank in ranks]
    if cuts[0] >= cuts[1]:
        raise ValueError("The two quantile cutoffs coincide")
    for row in rows:
        row["group"] = "long"
        if row["business_steps"] <= cuts[0]:
            row["group"] = "short"
        elif row["business_steps"] <= cuts[1]:
            row["group"] = "medium"
    groups = {}
    for label in ("short", "medium", "long"):
        selected = [row for row in rows if row["group"] == label]
        groups[label] = {
            "count": len(selected), "percent": 100 * len(selected) / size,
            "min_steps": min(row["business_steps"] for row in selected),
            "max_steps": max(row["business_steps"] for row in selected),
            "subsets": dict(Counter(row["subset"] for row in selected)),
        }
    unknown = Counter(name for row in rows for name in row["unregistered_tool_calls"])
    summary = {
        "source_batch": SOURCE_BATCH, "execution_backbone": "deepseek-v4-flash",
        "source_scope": "Frozen converted answer.answer_details retained sequence",
        "counting_rule": "Every non-Finish tool-call attempt counts once, including errors",
        "quantile_method": "Empirical inverse CDF (nearest rank), p=0.33 and p=0.67",
        "tie_rule": "All equal step counts share one group; cutoffs are inclusive",
        "query_count": size, "inputs": inputs, "quantile_ranks_one_based": ranks,
        "cutoffs": cuts, "groups": groups,
        "step_frequency": dict(sorted(Counter(row["business_steps"] for row in rows).items())),
        "zero_step_queries": sum(row["business_steps"] == 0 for row in rows),
        "queries_without_finish": sum(row["finish_calls"] == 0 for row in rows),
        "unregistered_tool_call_frequency": dict(unknown),
        "queries_with_unregistered_calls": sum(bool(row["unregistered_tool_calls"]) for row in rows),
        "records": rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "dfs_step_groups.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# DeepSeek DFS 步数分组", "",
        f"来源批次为 `{SOURCE_BATCH}`，采用冻结 converted 中最终保留的单条轨迹。",
        "每个非 Finish 工具调用计一步，失败调用和名称无效的调用尝试均计入。",
        "system、user、assistant 节点与 Finish 调用均不计步，重复调用逐次计数。", "",
        f"全部 {size} 题按业务调用次数排序。经验分位数采用 nearest-rank，",
        f"33% 和 67% 对应第 {ranks[0]}、{ranks[1]} 题，分界值为 {cuts[0]}、{cuts[1]} 步。",
        "相同步数放在同一组。", "",
        "| 分组 | 步数范围 | 题数 | 占比 | G2_instruction | G2_category | G3_instruction |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, title in (("short", "短轨迹"), ("medium", "中轨迹"), ("long", "长轨迹")):
        group = groups[label]
        counts = [str(group["subsets"].get(subset, 0)) for subset in SUBSETS]
        lines.append(
            f"| {title} | {group['min_steps']}–{group['max_steps']} | {group['count']} | "
            f"{group['percent']:.2f}% | " + " | ".join(counts) + " |"
        )
    lines.extend([
        "", f"零步数题目为 {summary['zero_step_queries']} 题，纳入短轨迹组。",
        f"保留路径中有 {summary['queries_without_finish']} 题缺少 Finish，仍纳入全量统计。",
        f"工具名未出现在该题工具列表中的调用尝试共 {sum(unknown.values())} 次，",
        f"涉及 {summary['queries_with_unregistered_calls']} 题，逐题名称保存在 JSON 中。", "",
        "上游转换器对 valid_data=true 使用最后一条 train_messages，",
        "对 valid_data=false 的 DFS 搜索树通过随机游走保留一条路径，转换器 seed=42。",
        "本统计沿用已冻结的 converted 路径。三个子集的题号与官方集合完全一致，",
        "三个来源文件的 SHA256 均与原批次清单一致。", "",
        "逐题题号、工具调用序列、步数及分组见 `dfs_step_groups.json`。", "",
    ])
    (args.output / "dfs_step_groups.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
