"""Build the offline concordance for manuscript variables from the publication ledger."""
import json
import re

from hypertext import link_css


def concordance(root, ledger):
    source = root / "scripts/binding_reader"
    css = (source / "style.css").read_text() + link_css(root)
    # Keep the search input small by sending only used values and their provenance.
    info = {"values": ledger["values"], "providers": ledger["providers"], "inputs": ledger["inputs"],
            "source_files": sorted(ledger["sources"])}
    packed = json.dumps(info, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
    packed = packed.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    payloads = {"CSS": css, "JS": (source / "reader.js").read_text(), "LEDGER": packed}
    # Substitute every placeholder in one pass so a payload containing a later
    # placeholder token is never substituted twice.
    template = (source / "template.html").read_text()
    return re.sub(r"__(CSS|JS|LEDGER)__", lambda match: payloads[match[1]], template)


def write_concordance(root, directory):
    destination = directory / "evidence"
    destination.mkdir()
    raw = (root / "evidence/manuscript_bindings.json").read_bytes()
    (destination / "manuscript_bindings.json").write_bytes(raw)
    (destination / "index.html").write_text(concordance(root, json.loads(raw)), encoding="utf-8")


def verify_concordance(root, directory, ledger):
    destination = directory / "evidence"
    if json.loads((destination / "manuscript_bindings.json").read_bytes()) != ledger:
        raise ValueError("Packaged manuscript bindings differ from the verified source ledger")
    if (destination / "index.html").read_text() != concordance(root, ledger):
        raise ValueError("Packaged variable concordance differs from rendered evidence")
