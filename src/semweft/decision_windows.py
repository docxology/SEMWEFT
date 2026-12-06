"""Strict token preference regions on matched, bias-free normalized output rays."""
from fractions import Fraction
import math


def _coefficient_pair(rows):
    if len(rows) != 2 or any(len(row) != 2 for row in rows):
        raise ValueError("Each arm requires intercept and slope for two token numerators")
    coeffs = [[float(item) for item in row] for row in rows]
    if not all(math.isfinite(item) for row in coeffs for item in row):
        raise ValueError("Expected finite stored coefficients")
    return tuple(Fraction(left)-Fraction(right) for left,right in coeffs)


def disagreement_window(same, opposite, doses=(0, 1)):
    """Measure the unit-dose interval on which two arms prefer different tokens.

    Each arm is a 2-by-2 array of affine numerator coefficients (intercept/slope,
    token). A common positive divisor within each arm leaves token order intact.
    Rational arithmetic preserves root order for the supplied binary64 values.
    Interval endpoints in the result are rounded for presentation.
    """
    arms = [_coefficient_pair(row) for row in (same, opposite)]
    if arms[0][0] != arms[1][0]:
        raise ValueError("Matched arms must share their initial token margin numerator")
    grid = tuple(float(t) for t in doses)
    if not grid or any(not math.isfinite(t) or not 0 <= t <= 1 for t in grid):
        raise ValueError("Doses must lie inside the unit interval")
    def disagree(t):
        return (arms[0][0]+t*arms[0][1]) * (arms[1][0]+t*arms[1][1]) < 0

    points = {Fraction(0),Fraction(1)}
    for intercept,slope in arms:
        if slope and 0 < -intercept/slope < 1:
            points.add(-intercept/slope)
    edges = sorted(points)
    intervals = [(lo,hi) for lo,hi in zip(edges,edges[1:]) if disagree((lo+hi)/2)]
    # With a common intercept a pair of affine gaps can disagree on at most one interval.
    if len(intervals) > 1:
        raise ArithmeticError("Disconnected strict disagreement on shared-origin rays")
    sampled = [disagree(Fraction(t)) for t in grid]
    if not intervals:
        return dict(interval=None, length=0.0, sampled=sampled)
    lo,hi = intervals[0]
    return dict(interval=[float(lo),float(hi)], closed=[disagree(lo),disagree(hi)],
                length=float(hi-lo), sampled=sampled)
