"""Strict manuscript field syntax, shared by document, metadata and caption sources."""
import re

TOKEN = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")


def occurrences(source, location):
    found = list(TOKEN.finditer(source))
    # TeX legitimately closes nested groups and may open a group around another
    # command. A double opening followed by an identifier is a binding attempt.
    remainder = TOKEN.sub(lambda m: " " * len(m[0]), source)
    invalid = re.search(r"\{\{\s*(?:[A-Za-z_]|\d|\}\})", remainder)
    if invalid:
        line = 1 + remainder[:invalid.start()].count("\n")
        raise ValueError(f"Malformed manuscript variable in {location} near line {line}")
    return found


def substitute(source, values, location):
    occurrences(source, location)
    def insert(match):
        key = match[1]
        if key not in values:
            raise ValueError(f"{location} references unknown binding {key}")
        return values[key]
    return TOKEN.sub(insert, source)
