"""Pin the shipped depth atlas byte-for-byte against a fresh rebuild.

If the shipped page ever drifts from its recorded evidence, this test fails
loudly: the comparison is plain equality, with no tolerance or repair here.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_depth_explorer


def test_shipped_depth_atlas_matches_a_fresh_rebuild(tmp_path, monkeypatch):
    out = tmp_path / "depth.html"
    monkeypatch.setattr(sys, "argv", ["build_depth_explorer", "--output", str(out)])
    build_depth_explorer.main()
    assert out.read_bytes() == (ROOT / "atlas/depth.html").read_bytes()