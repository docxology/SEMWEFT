import hashlib
import json

from semweft.cli import main


def test_stability_example_and_failed_retry(tmp_path):
    demo = tmp_path / "example"
    assert main(["example", str(demo)]) == 0
    source = demo / "peak_stability.json"
    output = tmp_path / "stability.json"
    command = ["stability", str(source), "--output", str(output)]
    assert main(command) == 0
    original = output.read_bytes()
    report = json.loads(original)
    assert report["kind"] == "semweft.peak_stability"
    assert report["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert report["family_ids"] == ["dialogue", "list", "prose"]
    assert report["clue_ids"] == [1, 2, 3]
    assert len(report["cells"]) == 8
    for cell in report["cells"]:
        assert len(cell["drop_joint"]) == 9
        if cell["depth"] == 0:
            assert cell["full"] is None and all(v is None for v in cell["drop_joint"])
        else:
            assert isinstance(cell["full"], bool)
    assert main(command) == 0 and output.read_bytes() == original
    assert main(["stability", str(source), "--output", str(source)]) == 2
    incomplete = json.loads(source.read_bytes())
    incomplete["observations"].pop()
    source.write_text(json.dumps(incomplete))
    assert main(command) == 2 and output.read_bytes() == original


def test_plot_uses_selected_cell_and_preserves_figure_on_invalid_selection(tmp_path):
    demo = tmp_path / "example"
    assert main(["example", str(demo)]) == 0
    report = tmp_path / "stability.json"
    assert main(["stability", str(demo / "peak_stability.json"), "--output", str(report)]) == 0
    figure = tmp_path / "stability.svg"
    args = ["plot", str(report), "--output", str(figure), "--cut", "1", "--bandwidth"]
    assert main([*args, "0.18"]) == 0
    original = figure.read_bytes()
    assert b"4 / 9 pass" in original
    assert main([*args, "7.5"]) == 2
    assert figure.read_bytes() == original
