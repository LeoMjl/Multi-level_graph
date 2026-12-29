"""Serialize model trajectories and bind their state evidence to the original turns."""

from collections import defaultdict
from dataclasses import asdict

from mlg.graph import EdgeType, NodeLevel, NodeStatus, TaskGraph
from mlg.methods.memory_units import atomic_units_from_history


def from_model_records(history, records):
    sources = defaultdict(list)
    for unit in atomic_units_from_history(history):
        sources[unit.trajectory_id, unit.state_index].append(unit)
    keys = iter(sources)

    def bind(tid, state=""):
        if next(keys, None) != (tid, state):
            raise ValueError(f"Model and source history differ at {tid}/{state}")
        units = sources[tid, state]
        if len({u.turn_index for u in units}) != 1:
            raise ValueError(f"Ambiguous provenance at {tid}/{state}")
        return units[0].turn_index, dict(
            trajectory_id=tid, memory_units=[asdict(u) for u in units],
            source_fragment_count=len(units),
        )

    graph = TaskGraph()
    task = graph.add_node(NodeLevel.L1, "LongMemEval-V2 shared trajectory memory", 0,
                          "T1", status=NodeStatus.ACTIVE)
    stage = graph.add_node(NodeLevel.L2, "memory_retrieval", 0, "T1.S1",
                           status=NodeStatus.ACTIVE,
                           metadata={"stage": "memory_retrieval", "progression": []})
    graph.add_edge(task, stage, EdgeType.INCLUSION)

    requests = []
    current = parent = previous = None
    for trajectory, request in records:
        tid = trajectory["trajectory_id"]
        requests.append(request)
        if tid != current:
            turn, meta = bind(tid)
            meta["memory_unit_kind"] = "trajectory_header"
            node = graph.add_node(NodeLevel.L3, f"Trajectory {tid}", turn,
                                  f"T1.S1.Trajectory{turn}", status=NodeStatus.DONE,
                                  value=meta["memory_units"][0]["text"],
                                  sub_type="Trajectory", metadata=meta)
            graph.add_edge(stage, node, EdgeType.INCLUSION)
            if parent:
                graph.add_edge(parent, node, EdgeType.MAINLINE)
            current, parent, previous, ordinal = tid, node, None, 0
        for row in trajectory["states"]:
            state = str(row["state_index"])
            turn, meta = bind(tid, state)
            ordinal += 1
            meta.update(state_index=state, state_ordinal=ordinal,
                        memory_unit_kind="trajectory_state_group",
                        evidence=row["evidence"], request_sha256=request)
            node = graph.add_node(
                NodeLevel.L4, f"State {state}", turn,
                f"{graph.nodes[parent].path}.State{ordinal}", status=NodeStatus.DONE,
                value=row["summary"], sub_type="TrajectoryState", metadata=meta,
            )
            graph.add_edge(parent, node, EdgeType.INCLUSION)
            graph.add_edge(node, parent, EdgeType.DEPENDENCY, {"reason": "state_of_trajectory"})
            if previous:
                graph.add_edge(previous, node, EdgeType.MAINLINE, {"reason": "state_transition"})
            previous = node
    if not requests or next(keys, None) is not None:
        raise ValueError("Model output does not cover the full history")
    return graph, requests
