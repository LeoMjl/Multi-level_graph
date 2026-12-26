"""Trace a tool observation into the next step. Runs locally without an API key."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "M3" / "src"))

from mlg.graph import EdgeType, NodeStatus
from mlg.stabletoolbench import ToolTrajectoryGraph


def select_city(context):
    """Stand in for the model's dependency decision in this two-step example."""
    selected = [
        {"node_id": node["node_id"], "relation_type": "state",
         "rationale": "The weather lookup needs the destination city.",
         "evidence": node["value"]}
        for node in context["candidates"]
        if node["provenance"].get("state_key") == "city"
        and node["status"] == NodeStatus.ACTIVE.value
    ]
    return selected, {"status": "local", "calls": 0, "tokens": 0}


def trace(city):
    tools = [
        {"type": "function", "function": {
            "name": name, "parameters": {"type": "object", "properties": fields},
        }}
        for name, fields in [("itinerary", {}), ("weather", {"city": {"type": "string"}})]
    ]
    plan = {"stages": [{"id": "S1", "name": "Check the forecast",
                        "goal": "Get the weather for the destination"}], "global_state": []}
    task = ToolTrajectoryGraph("Prepare for my trip", tools, plan, dependency_filter=select_city)
    read, lookup = task.expand_stage(task.stage_to_expand(), [
        {"id": "A", "name": "Read itinerary", "candidate_tools": ["itinerary"]},
        {"id": "B", "name": "Check weather", "candidate_tools": ["weather"],
         "depends_on": ["A"]},
    ])
    if task.schedule() != read:
        raise RuntimeError("The itinerary must be read first")

    # A local fixture supplies the tool response. The graph handles the write and selection.
    call = task.add_call("itinerary", "{}", read)
    observation = task.add_observation(
        call, f"Destination is {city}.", 0, validation_outcome="done",
        state_updates=[{"key": "city", "value": city, "scope": "step", "evidence": city}],
    )
    if task.schedule() != lookup:
        raise RuntimeError("The weather step was not scheduled")
    graph = task.graph
    state = next(graph.nodes[edge.source_id] for edge in graph.edges
                 if edge.target_id == lookup and edge.edge_type == EdgeType.DEPENDENCY
                 and graph.nodes[edge.source_id].metadata.get("state_key") == "city")
    if state.metadata["source_observation"] != observation:
        raise RuntimeError("The selected city lost its source")
    print(f"1. {graph.nodes[read].content} -> {graph.nodes[observation].value}")
    print(f"2. Write state -> {state.metadata['state_key']} = {state.value}")
    print(f"3. {graph.nodes[lookup].content} <- {state.metadata['state_key']} = {state.value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default="Paris", help="Destination in the sample itinerary")
    trace(parser.parse_args().city)
