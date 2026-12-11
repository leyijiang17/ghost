"""GHOST: Gene-regulation and Homeostasis in Optimal Single-cell Transport."""

from importlib.metadata import PackageNotFoundError, version

from .cost import (
    PCAResult,
    ScalingResult,
    build_regulation_matrix,
    form_effective_cost,
    match_compatibility_scale,
    prepare_masses,
    regulatory_compatibility,
    regulatory_whitening,
    resolve_regulatory_centre,
    squared_pc_distances,
    validate_inputs,
    weighted_pca,
)
from .dynamics import (
    AngularResult,
    DynamicsResult,
    OperatorResult,
    SignCheck,
    angular_diagnostic,
    check_signs,
    reconstruct_operator,
    transition_dynamics,
)
from .hodge import (
    HodgeResult,
    ReachabilityResult,
    complete_graph_hodge,
    reachability_graph,
)
from .nirvana import OpenResult, solve_open_ot
from .pipeline import GHOST, GhostResult, ghost
from .sinkhorn import SinkhornResult, solve_entropic_ot

try:
    __version__ = version("ghost-ot")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0+unknown"

__all__ = [
    "GHOST",
    "AngularResult",
    "DynamicsResult",
    "GhostResult",
    "HodgeResult",
    "OpenResult",
    "OperatorResult",
    "PCAResult",
    "ReachabilityResult",
    "ScalingResult",
    "SignCheck",
    "SinkhornResult",
    "angular_diagnostic",
    "build_regulation_matrix",
    "check_signs",
    "complete_graph_hodge",
    "form_effective_cost",
    "ghost",
    "match_compatibility_scale",
    "prepare_masses",
    "reachability_graph",
    "reconstruct_operator",
    "regulatory_compatibility",
    "regulatory_whitening",
    "resolve_regulatory_centre",
    "solve_entropic_ot",
    "solve_open_ot",
    "squared_pc_distances",
    "transition_dynamics",
    "validate_inputs",
    "weighted_pca",
]
