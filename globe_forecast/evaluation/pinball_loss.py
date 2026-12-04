"""
Pooled pinball loss - the scoring function both the baseline and
the hybrid model are compared on.

Expected bug: it can be undefined without a realised price attached
to each ForecastResult the function polled_pinball_loss() raises rather
silently skipping, because a silent skip could hide a whole city's worth of missing
ground truth.
"""

from __future__ import annotations
from typing import Sequence
from globe_forecast.models.base import ForecastResult

DEFAULT_QUANTILE_LEVELS: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)

def pinball_loss(actual: float, predicted_quantile: float, quantile_level: float) -> float:
    """ (origin, quantile level) pinball loss term"""
    if actual >= predicted_quantile:
        return (actual - predicted_quantile) * quantile_level
    return (predicted_quantile - actual) * (1 - quantile_level)

def pooled_pinball_loss(results: Sequence[ForecastResult], normalize: bool = False) -> float:
    """Average pinball loss across every (result, quantile level) pair.

    normalize initialized as true divides each loss term by its own
    realised_price first, turning it into a scale-free quantity. Avoid dominance
    of the largest absolute price in the pooled average.
    (e.g. Nikkei ~¥70,000 vs S&P ~7,400)"""
    if not results:
        raise ValueError("pooled_pinball_loss() called with an empty results list.")

    losses: list[float] = []
    for result in results:
        if result.realised_price is None:
            raise ValueError(
                f"ForecastResult for {result.city} at origin {result.origin_date} "
                f"has no realised_price - attach it with with_realised_price() "
                f"before scoring."
            )
        for level, predicted_q in result.quantiles.items():
            loss = pinball_loss(result.realised_price, predicted_q, level)
            if normalize:
                loss = loss / result.realised_price
            losses.append(loss)

    return sum(losses) / len(losses)