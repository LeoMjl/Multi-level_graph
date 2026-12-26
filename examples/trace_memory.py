"""Trace a tool observation into the next step. Runs locally without an API key."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "M3" / "src"))

from mlg.graph import EdgeType, NodeStatus
from mlg.stabletoolbench import ToolTrajectoryGraph


def select_city(context):
    """Use the active destination only when selecting inputs for the weather step."""
    if context["target"]["provenance"].get("plan_ref") != "B":
        return [], {"status": "local", "calls": 0, "tokens": 0}
    selected = [
        {"node_id": node["node_id"], "relation_type": "state",
         "rationale": "The weather lookup needs the destination city.",
         "evidence": node["value"]}
        for node in context["candidates"]
        if node["provenance"].get("state_key") == "city"
        and node["status"] == NodeStatus.ACTIVE.value
    ]
    return selected, {"status": "local", "calls": 0, "tokens": 0}


def record_city(task, step, tool, city, scope):
    """Simulate a successful tool response and let the graph update pending steps."""
    if task.schedule() != step:
        raise RuntimeError("Unexpected step order")
    call = task.add_call(tool, "{}", step)
    observation = task.add_observation(
        call, f"Destination is {city}.", 0, validation_outcome="done",
        state_updates=[{"key": "city", "value": city, "scope": scope, "evidence": city}],
    )
    return observation


def selected_city(graph, lookup, observation):
    states = [
        graph.nodes[edge.source_id] for edge in graph.edges
        if edge.target_id == lookup and edge.edge_type == EdgeType.DEPENDENCY
        and graph.nodes[edge.source_id].metadata.get("state_key") == "city"
    ]
    if len(states) != 1 or states[0].metadata["source_observation"] != observation:
        raise RuntimeError("Expected one city from the latest observation")
    return states[0]


def trace(city, update_city=None):
    tools = [
        {"type": "function", "function": {
            "name": name, "parameters": {"type": "object", "properties": fields},
        }}
        for name, fields in [("itinerary", {}), ("amendment", {}),
                             ("weather", {"city": {"type": "string"}})]
    ]
    plan = {"stages": [{"id": "S1", "name": "Check the forecast",
                        "goal": "Get the weather for the destination"}], "global_state": []}
    task = ToolTrajectoryGraph("Prepare for my trip", tools, plan, dependency_filter=select_city)
    steps = [{"id": "A", "name": "Read itinerary", "candidate_tools": ["itinerary"]}]
    if update_city:
        steps.append({"id": "U", "name": "Read amendment", "candidate_tools": ["amendment"]})
    steps.append({"id": "B", "name": "Check weather", "candidate_tools": ["weather"],
                  "depends_on": [steps[-1]["id"]]})
    read, *changes, lookup = task.expand_stage(task.stage_to_expand(), steps)
    graph = task.graph
    # Two different steps can update the same key when both writes share a stage.
    scope = "stage" if changes else "step"
    observation = record_city(task, read, "itinerary", city, scope)
    state = selected_city(graph, lookup, observation)
    print(f"1. {graph.nodes[read].content} -> {graph.nodes[observation].value}")
    print(f"2. Write state -> city = {state.value}")
    if changes:
        previous = state
        observation = record_city(task, changes[0], "amendment", update_city, scope)
        state = selected_city(graph, lookup, observation)
        if previous.status != NodeStatus.DONE or state.status != NodeStatus.ACTIVE:
            raise RuntimeError("The old and current city must have distinct lifecycle states")
        print(f"3. Read amendment -> {graph.nodes[observation].value}")
        print(f"4. Refresh state -> {previous.value} (Done), {state.value} (Active)")
    if task.schedule() != lookup:
        raise RuntimeError("The weather step was not scheduled")
    print(f"{5 if changes else 3}. {graph.nodes[lookup].content} <- city = {state.value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default="Paris", help="Destination in the sample itinerary")
    parser.add_argument("--update-city", help="Revised destination received before the weather lookup")
    args = parser.parse_args()
    trace(args.city, args.update_city)
