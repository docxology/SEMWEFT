"""Verify the source epoch of a recorded acquisition across distribution releases."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import subprocess
import tomllib

STUDY_COMMIT = "0573bd19dbcf43d5971cf35da687dc41ce06a09c"
DISTRIBUTION = ("pyproject.toml", "uv.lock")
VERIFIER = "scripts/fresh_targets_analyze.py"
# Project fields read by people and package indexes. None of them enters an
# installed environment, so a release may add or edit them over frozen captures.
DISPLAY_FIELDS = ("readme", "license", "license-files", "authors", "maintainers", "keywords", "classifiers", "urls")
# Publication plates read the repository's evidence/ folder. Leaving them out of
# the wheel changes what an installed package carries, never what a checkout runs.
CHECKOUT_ONLY_MODULES = ("atlas", "depth_plates", "fresh_targets_plate", "generalization_plates",
                         "matched_outcomes_plate", "peak_stability_plate", "readout_figure", "seal_bat_plate",
                         "series_plate", "transfer_plates", "uncertainty_plot")


def scientific_metadata(name, data):
    """Retain dependency constraints, artifact pins and every non-version setting."""
    document = tomllib.loads(data.decode())
    if name == "pyproject.toml":
        project = document["project"]
    elif name == "uv.lock":
        project, = (p for p in document["package"] if p["name"] == "semweft")
    else:
        raise ValueError(f"Unexpected distribution file {name}")
    if project["name"] != "semweft":
        raise ValueError("Unexpected package identity")
    del project["version"]
    return document


def _display_and_wheel_scope(old_project, new_project):
    """Remove display fields and a wheel exclusion of publication plates, or refuse."""
    for document in (old_project, new_project):
        for field in DISPLAY_FIELDS:
            document["project"].pop(field, None)
    old_target = old_project["tool"]["hatch"]["build"]["targets"]["wheel"]
    new_target = new_project["tool"]["hatch"]["build"]["targets"]["wheel"]
    if "exclude" in old_target or "exclude" not in new_target:
        return True
    excluded = new_target.pop("exclude")
    allowed = {f"src/semweft/{module}.py" for module in CHECKOUT_ONLY_MODULES}
    return (isinstance(excluded, list) and bool(excluded) and all(isinstance(path, str) for path in excluded)
            and excluded == sorted(set(excluded)) and set(excluded) <= allowed)


def _frozen_distribution_matches(current, archived):
    """Compare the capture environment across compatible distribution releases.

    Remove only the new declaration and its three matching lock representations
    before comparing the entire manifest and lock. This keeps existing groups,
    activations, package sources, transitive versions and artifact hashes bound.
    Allow only the registered scientific figure protocols to be bundled under
    their original package-data names. These mappings add no capture dependency.
    Display fields and a wheel exclusion limited to the named publication plates
    are removed before the comparison; every other field stays bound.
    """
    manifest, lock = DISTRIBUTION
    old_project = scientific_metadata(manifest, archived[manifest])
    new_project = scientific_metadata(manifest, current[manifest])
    try:
        if not _display_and_wheel_scope(old_project, new_project):
            return False
        old_wheel = old_project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
        new_wheel = new_project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    except (KeyError, TypeError):
        return False
    for protocol in ("data/causal_protocol.json", "data/seal_bat.json"):
        if protocol not in old_wheel and new_wheel.get(protocol) == f"semweft/{protocol}":
            del new_wheel[protocol]
    old_groups = old_project["project"]["optional-dependencies"]
    new_groups = new_project["project"]["optional-dependencies"]
    captured = set(old_project["project"]["dependencies"] + old_groups["research"])
    new_lock = scientific_metadata(lock, current[lock])
    root_package, = (p for p in new_lock["package"] if p["name"] == "semweft")
    metadata = root_package["metadata"]
    for group in new_groups.keys() - old_groups.keys():
        pins = new_groups.pop(group)
        if (not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", group) or not isinstance(pins, list)
                or not pins or not all(isinstance(pin, str) and pin in captured for pin in pins)
                or len(pins) != len(set(pins))):
            return False
        dependencies = []
        for pin in sorted(pins):
            name, version = pin.split("==")
            dependencies.append({"name": name})
            declared = {"name": name, "marker": f"extra == '{group}'", "specifier": f"=={version}"}
            if declared not in metadata["requires-dist"]:
                return False
            metadata["requires-dist"].remove(declared)
        if (root_package["optional-dependencies"].pop(group, None) != dependencies
                or group not in metadata["provides-extras"]):
            return False
        metadata["provides-extras"].remove(group)
    return new_project == old_project and new_lock == scientific_metadata(lock, archived[lock])


def _study_file(root, name):
    return subprocess.check_output(
        ["git", "-C", str(root), "show", f"{STUDY_COMMIT}:{name}"],
        stdin=subprocess.DEVNULL, timeout=20,
    )


def bound_source(root: Path, name: str, expected: str):
    """Authenticate the recorded epoch and compare the current capture environment."""
    current = (root / name).read_bytes()
    if hashlib.sha256(current).hexdigest() == expected:
        return True
    if name not in (*DISTRIBUTION, VERIFIER):
        return False
    historical = _study_file(root, name)
    if hashlib.sha256(historical).hexdigest() != expected:
        return False
    if name == VERIFIER:
        return True
    other, = (filename for filename in DISTRIBUTION if filename != name)
    return _frozen_distribution_matches(
        {name: current, other: (root / other).read_bytes()},
        {name: historical, other: _study_file(root, other)},
    )


def verify_replay_sources(root, new, published, permitted):
    """Compare genuine independent receipts after validating both metadata epochs."""
    if new.keys() != published.keys():
        return False
    return all(
        new[name] == published[name] or
        (name in permitted and all(bound_source(root, name, row[name]) for row in (new, published)))
        for name in new
    )
