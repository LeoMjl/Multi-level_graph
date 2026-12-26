from mlg.methods.baselines import (
    AtomicRagMethod,
    BoundedContextMethod,
    PlanAndSolveMethod,
    RawRagMethod,
    TruncatedContextMethod,
)
from mlg.methods.ours import (
    OursFullMethod,
    OursWithoutActivePoolMethod,
    OursWithoutDependencyMethod,
    OursWithoutHierarchyMethod,
    OursWithoutMainlineMethod,
)
from mlg.methods.transitions import TransitionMethod
from mlg.methods.hybrid import HybridMethod
from mlg.methods.focused import FocusedMethod
from mlg.methods.semantic import ManualMethod, SemanticMethod
from mlg.methods.paths import PathMethod, RoutedMethod, StepMethod
from mlg.methods.locomo_official import (
    OfficialBaseContextMethod,
    OfficialIncrementalSummarizationMethod,
    OfficialLongContextMethod,
)

from collections.abc import Mapping


def __getattr__(name):
    if name == "MagmaMethod":
        from mlg.methods.magma import MagmaMethod
        globals()[name] = MagmaMethod
        return MagmaMethod
    raise AttributeError(name)


class _MethodRegistry(Mapping):
    """Keep optional MAGMA dependencies out of unrelated/offline imports."""

    def __init__(self, methods):
        self._methods = methods

    def __getitem__(self, key):
        if key == "magma":
            return __getattr__("MagmaMethod")
        return self._methods[key]

    def __iter__(self):
        yield "magma"
        yield from self._methods

    def __len__(self):
        return len(self._methods) + 1

    def __contains__(self, key):
        return key == "magma" or key in self._methods

METHODS = _MethodRegistry({
    "ours_transition": TransitionMethod,
    "ours_hybrid": HybridMethod,
    "ours_focused": FocusedMethod,
    "ours_semantic": SemanticMethod,
    "ours_manual": ManualMethod,
    "ours_paths": PathMethod,
    "ours_steps": StepMethod,
    "ours_routed": RoutedMethod,
    "ours_full": OursFullMethod,
    "ours_wo_hier": OursWithoutHierarchyMethod,
    "ours_wo_mainline": OursWithoutMainlineMethod,
    "ours_wo_dep": OursWithoutDependencyMethod,
    "ours_wo_active_pool": OursWithoutActivePoolMethod,
    "truncated_context": TruncatedContextMethod,
    "bounded_context": BoundedContextMethod,
    "raw_rag": RawRagMethod,
    "atomic_rag": AtomicRagMethod,
    "plan_and_solve": PlanAndSolveMethod,
    "official_base": OfficialBaseContextMethod,
    "official_long_context": OfficialLongContextMethod,
    "official_incremental": OfficialIncrementalSummarizationMethod,
})

__all__ = [
    "METHODS",
    "TransitionMethod",
    "HybridMethod",
    "FocusedMethod",
    "SemanticMethod",
    "ManualMethod",
    "PathMethod",
    "StepMethod",
    "RoutedMethod",
    "OursFullMethod",
    "OursWithoutHierarchyMethod",
    "OursWithoutMainlineMethod",
    "OursWithoutDependencyMethod",
    "OursWithoutActivePoolMethod",
    "TruncatedContextMethod",
    "BoundedContextMethod",
    "RawRagMethod",
    "AtomicRagMethod",
    "PlanAndSolveMethod",
    "OfficialBaseContextMethod",
    "OfficialLongContextMethod",
    "OfficialIncrementalSummarizationMethod",
]
