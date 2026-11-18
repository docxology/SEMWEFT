"""Frozen replication design for disjoint, paired decoder training seeds."""
from pathlib import Path
import tomllib


def read_design(path):
    with Path(path).open("rb") as stream:
        plan = tomllib.load(stream)
    original, fresh = plan["original"], plan["fresh"]
    seeds = original + fresh
    if len(set(seeds)) != len(seeds) or min(len(original), len(fresh)) < 2:
        raise ValueError("Two disjoint cohorts with at least two seeds each are required")
    if len(seeds) > 16 or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Exact paired sign enumeration permits at most 16 integer seed IDs")
    if plan["schema"] != 1 or len(plan["arms"]) != len(set(plan["arms"])):
        raise ValueError("Invalid design schema or repeated arm")
    a = plan["analysis"]
    if set(a["references"]) != set(plan["arms"]) - {a["candidate"]}:
        raise ValueError("Analysis must compare the candidate with each other arm")
    if (a["primary_cohort"] != "fresh" or a["primary_metric"] not in a["metrics"]
            or not set(a["primary_references"]).issubset(a["references"])
            or a["endpoint"] != max(plan["checkpoints"]) or not 0 < a["familywise_alpha"] < 1):
        raise ValueError("Invalid primary estimand")
    return plan
