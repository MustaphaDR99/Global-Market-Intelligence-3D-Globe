""" Diebold-Mariano test: is one model really better than another, or just lucky?

Input consists of the losses of two models on the same dates, in date order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats