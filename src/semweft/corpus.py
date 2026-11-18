"""Frozen paired contexts for a contextual-token study.

Each row ends at the same next-token decision and contains exactly one anchored
occurrence of " bank". All documents sharing a prompt family share a split.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Context:
    family: str
    variant: int
    sense: str
    split: str
    medium: str
    text: str

    @property
    def key(self) -> str:
        return f"{self.family}-{self.variant}-{self.sense}"


CUE = "\nClassify the sense of the word in the passage. The topic is"
TOKEN_OPTIONS = (" finance", " geography")

# Each pair describes the same observation type in the two domains. These
# are authored experimental inputs, not samples from a general language corpus.
FAMILIES = (
    ("visit", "train", "prose", (
        ("Having saved their first paycheck, the visitors entered the bank.", "Watching the current rise, the visitors approached the bank."),
        ("To discuss refinancing a mortgage, Nina visited the bank.", "To watch the otters in the stream, Nina visited the bank."))),
    ("notice", "train", "prose", (
        ("The posted deposit rates were visible from the bank.", "The flood marks were visible from the bank."),
        ("A branch manager pinned a loan notice inside the bank.", "A ranger placed a flood notice beside the bank."))),
    ("survey", "train", "prose", (
        ("The auditors measured loan defaults at the bank.", "The surveyors measured soil loss at the bank."),
        ("Analysts monitored the reserve ratio at the bank.", "Hydrologists monitored the water level at the bank."))),
    ("photograph", "train", "prose", (
        ("The photograph shows tellers counting currency at the bank.", "The photograph shows willows dipping into the water from the bank."),
        ("In the picture the armored van collects cash from the bank.", "In the picture the small boat pulls away from the bank."))),
    ("request", "test", "prose", (
        ("The applicant asked about an overdraft at the bank.", "The paddler asked where to land beside the bank."),
        ("Jo asked a teller to replace her debit card at the bank.", "Jo asked a fisherman where the reeds grow along the bank."))),
    ("repair", "test", "prose", (
        ("The mechanic repaired the vault door at the bank.", "The crew repaired a flood barrier along the bank."),
        ("A technician replaced the ATM at the bank.", "A landscaper replanted native sedges on the bank."))),
    ("python_doc", "test", "code", (
        ('def audit(records):\n    """Reconcile customer deposits at the bank."""', 'def audit(records):\n    """Measure sediment deposits along the bank."""'),
        ('def inspect(sample):\n    """Check the cash reserves of the bank."""', 'def inspect(sample):\n    """Check the gravel slope of the bank."""'))),
    ("python_comment", "test", "code", (
        ("# Record loan balances for the bank.\nvalue = total / accounts", "# Record erosion distances for the bank.\nvalue = total / transects"),
        ("# Check the mortgages issued by the bank.\nresult = count(records)", "# Check the trees rooted on the bank.\nresult = count(records)"))),
)


def contexts() -> list[Context]:
    return [
        Context(family, index, sense, split, medium, passage + CUE)
        for family, split, medium, pairs in FAMILIES
        for index, pair in enumerate(pairs)
        for sense, passage in zip(("finance", "geography"), pair, strict=True)
    ]
