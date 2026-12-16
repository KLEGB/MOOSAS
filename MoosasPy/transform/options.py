"""Configuration contract for the geometry transformation pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ZoningMode = Literal[
    "real",
    "real_convex",
    "outer",
    "outer_convex",
    "outer_core",
    "obb",
    "obb_core",
]
VALID_ZONING_MODES: tuple[str, ...] = (
    "real",
    "real_convex",
    "outer",
    "outer_convex",
    "outer_core",
    "obb",
    "obb_core",
)


@dataclass(frozen=True)
class TransformOptions:
    """Options for orchestrating a geometry transformation."""

    solve_duplicated: bool = True
    solve_redundant: bool = True
    solve_overlap: bool = True
    break_wall_vertical: bool = True
    break_wall_horizontal: bool = True
    attach_shading: bool = False
    zoning_mode: ZoningMode = "real"
    standardize: bool = False

    def __post_init__(self) -> None:
        if self.zoning_mode not in VALID_ZONING_MODES:
            raise ValueError(
                f"Invalid zoning_mode {self.zoning_mode!r}; expected one of {VALID_ZONING_MODES}."
            )

