"""
RUSLP: Robust Unsupervised Feature Selection with Local Preserving

This package implements the RUSLP algorithm for unsupervised feature selection
based on orthogonally constrained matrix factorization with local preserving.

Main components:
- ruslp: Core RUSLP algorithm
- construct_w: Graph construction utilities
- litekmeans: K-means clustering
- Evaluation metrics: NMI, ACC, Mutual Information
- Utility functions: Distance calculation, Hungarian algorithm
"""

from .ruslp import ruslp
from .construct_w import constructW
from .litekmeans import litekmeans
from .mutual_info import MutualInfo
from .nmi_max_lei import NMI_max_lei
from .nmi_sqrt_lei import NMI_sqrt_lei
from .acc_lei import ACC_Lei
from .best_map import bestMap
from .hungarian import hungarian
from .eu_dist2 import EuDist2
from .l21 import L21

__version__ = "1.0.0"
__author__ = "RUSLP Team"

__all__ = [
    'ruslp',
    'constructW', 
    'litekmeans',
    'MutualInfo',
    'NMI_max_lei',
    'NMI_sqrt_lei', 
    'ACC_Lei',
    'bestMap',
    'hungarian',
    'EuDist2',
    'L21'
]
