"""Compare recomputed records while allowing last-bit floating point differences."""
import math


def same_record(actual, expected, tolerance=1e-9):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            same_record(actual[key], expected[key], tolerance) for key in expected)
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            same_record(item, original, tolerance) for item, original in zip(actual, expected))
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        return actual == expected
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and math.isclose(
            actual, expected, rel_tol=tolerance, abs_tol=1e-12)
    return actual == expected
