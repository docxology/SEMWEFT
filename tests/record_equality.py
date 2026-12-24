"""Compare recomputed records while allowing last-bit floating point differences."""
import math


def assert_close_records(actual, expected, path=""):
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"Expected an object at {path}"
        assert set(actual) == set(expected), f"Keys differ at {path}"
        for key in expected:
            assert_close_records(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"Expected a list at {path}"
        assert len(actual) == len(expected), f"Length differs at {path}"
        for index, (item, original) in enumerate(zip(actual, expected)):
            assert_close_records(item, original, f"{path}[{index}]")
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        assert actual == expected, f"Value differs at {path}: {actual!r} != {expected!r}"
    elif isinstance(expected, (int, float)):
        assert isinstance(actual, (int, float)), f"Expected a number at {path}"
        assert math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12), (
            f"Numeric value differs at {path}: {actual!r} != {expected!r}"
        )
    else:
        assert actual == expected, f"Value differs at {path}: {actual!r} != {expected!r}"
