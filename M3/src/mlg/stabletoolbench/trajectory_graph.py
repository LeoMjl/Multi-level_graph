"""Public entry point for the StableToolBench execution graph."""

from mlg.stabletoolbench.progressive_graph import (
    ProgressiveToolGraph as ToolTrajectoryGraph,
)

__all__ = ["ToolTrajectoryGraph"]
