"""Load the shared official-code MAGMA adapter."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from baselines.magma.adapter import MagmaMethod

__all__ = ["MagmaMethod"]
