"""Algorithms for paired-measurement allocation in multimodal fairness audits."""

from .allocation import greedy_max_allocation, neyman_allocation, weight_allocation
from .estimators import (
    cam_two_control,
    em_cell_rate,
    paired_rate,
    ppi_control,
    product_rate,
)
from .ppi import ppi_single, ppi_two_score
from .robust import robust_allocation

__all__ = [
    "cam_two_control",
    "em_cell_rate",
    "greedy_max_allocation",
    "neyman_allocation",
    "paired_rate",
    "ppi_control",
    "ppi_single",
    "ppi_two_score",
    "product_rate",
    "robust_allocation",
    "weight_allocation",
]
