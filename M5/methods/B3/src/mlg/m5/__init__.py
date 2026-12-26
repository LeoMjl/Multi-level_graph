"""Method settings and import path for the common baseline runtime."""
from pathlib import Path

CONDITION = "flat_vector_rag"
MAX_HAN = 3500
METHOD_ROOT = Path(__file__).resolve().parents[3]
__path__.append(str(METHOD_ROOT.parent / "shared" / "src" / "mlg" / "m5"))
