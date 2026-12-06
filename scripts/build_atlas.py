"""Build all manuscript figures and bind their captions to the consumed evidence."""

import hashlib
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib.pyplot as plt
import numpy as np

from semweft import atlas, depth_plates, generalization_plates, transfer_plates
from semweft.fresh_targets_plate import fresh_targets
from semweft.matched_outcomes_plate import matched_outcomes
from semweft.series_plate import seed_series
from semweft.peak_stability_plate import peak_stability
from factorial_plate import factorial_study
from crossing_plate import material_crossing
from context_plate import context_transfer
from angular_plate import angular_fields
from training_transfer_plate import training_transfer
from component_plate import component_interactions
from planar_plate import planar_modes
from ledger_plate import peak_rule_join
from stage_plate import training_stage
from anchor_plate import anchor_patching
from paper_round_values import values as round_values
from paper_stage_values import values as stage_values
from paper_ledger_values import values as ledger_values
from weight_plate import training_weights
from paper_seed_transfer_values import values as training_transfer_values
from paper_crossing_values import values as crossing_values
from fiber_dose_plate import fiber_dose
from paper_fiber_dose_values import values as dose_values
from semweft.seal_bat_plate import seal_bat_replication
from paper_late_protocol_values import values as late_values
from paper_stability_values import values as stability_values
from paper_visual_values import values as visual_values, substitute, TOKEN
from paper_metadata_values import values as metadata_values
from semweft.readout_figure import plot_readout
from semweft.uncertainty_plot import uncertainty

SYNTH = ["synthetic_arrays.npz", "synthetic_summary.json"]
CATALOG = ROOT / "data/figure_catalog.toml"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    output = ROOT / "output/figures"
    output.mkdir(parents=True, exist_ok=True)
    registry = {}
    variables = visual_values(ROOT)
    variables.update(metadata_values(ROOT))
    variables.update(late_values(ROOT))
    variables.update(stability_values(ROOT))
    variables.update(dose_values(ROOT))
    variables.update(crossing_values(ROOT))
    variables.update(training_transfer_values(ROOT))
    variables.update(ledger_values(ROOT))
    variables.update(stage_values(ROOT))
    variables.update(round_values(ROOT))
    with np.load(ROOT / "evidence" / SYNTH[0]) as z:
        with CATALOG.open("rb") as stream:
            plates = sorted(tomllib.load(stream)["plate"], key=lambda plate: plate["section"])
        for i, plate in enumerate(plates):
            name, section, heading = plate["name"], plate["section"], plate["heading"]
            inputs = plate["inputs"]
            caption_template = plate["caption"].strip()
            caption = substitute(caption_template, variables)
            alt_template = plate["alt"].strip()
            alt = substitute(alt_template, variables)
            used = list(inputs)
            audit_plots = {"uncertainty": uncertainty, "readout_sweep": plot_readout}
            if name == "fresh_targets":
                draw = fresh_targets
                design = ROOT / "data/fresh_targets.json"
                manifest = atlas.load(inputs[2])
                if sha(design) != manifest["design_sha256"] or sha(ROOT / "evidence" / inputs[1]) != manifest["observations_sha256"]:
                    raise ValueError("Fresh-target figure inputs differ from the capture manifest")
                with np.load(ROOT / "evidence" / inputs[1], allow_pickle=False) as arrays:
                    fig = draw(atlas.load(inputs[0]), json.loads(design.read_bytes()), arrays)
            elif name in {"component_interactions", "planar_modes", "peak_rule_join"}:
                draw = {"component_interactions": component_interactions, "planar_modes": planar_modes,
                        "peak_rule_join": peak_rule_join}[name]
                fig = draw(atlas.load(inputs[0]))
            elif name == "training_stage":
                draw = training_stage
                fig = draw(*(atlas.load(path) for path in inputs))
            elif name == "anchor_patching":
                draw = anchor_patching
                fig = draw(atlas.load(inputs[0]))
            elif name == "training_weights":
                draw = training_weights
                fig = draw(atlas.load(inputs[0]))
            elif name == "training_transfer":
                draw = training_transfer
                fig = draw(atlas.load(inputs[0]))
            elif name == "angular_fields":
                draw = angular_fields
                fig = draw(atlas.load(inputs[0]))
            elif name == "context_transfer":
                draw = context_transfer
                fig = draw(atlas.load(inputs[0]))
            elif name == "material_crossing":
                draw = material_crossing
                fig = draw(atlas.load(inputs[0]))
            elif name == "fiber_dose":
                draw = fiber_dose
                fig = draw(atlas.load(inputs[0]))
            elif name == "factorial_study":
                draw = factorial_study
                fig = draw(atlas.load(inputs[0]))
            elif name == "seal_bat_replication":
                draw = seal_bat_replication
                fig = draw(*(atlas.load(path) for path in inputs))
            elif name == "peak_stability":
                draw = peak_stability
                fig = draw(atlas.load(inputs[0]))
            elif name == "matched_outcomes":
                draw = matched_outcomes
                fig = draw(atlas.load(inputs[0]), atlas.load(inputs[1]))
            elif name == "seed_series":
                draw = seed_series
                study = atlas.load(inputs[0])
                executions = atlas.load(inputs[1])["executions"]
                runs = []
                for job in executions:
                    if job["arm"] in ("field", "ordinary", "shuffled"):
                        path = f"series_runs/{job['arm']}-{job['seed']}.json"
                        if sha(ROOT / "evidence" / path) != job["measurement_sha256"]:
                            raise ValueError(f"Training run differs from its recorded digest: {path}")
                        runs.append(atlas.load(path))
                        used.append(path)
                fig = draw(study, runs)
            elif name == "donor_specificity":
                draw = generalization_plates.donor_specificity
                fig = draw(atlas.load(inputs[0]), atlas.load(inputs[1])["contrasts"])
            elif name == "lexical_generalization":
                draw = generalization_plates.lexical_generalization
                fig = draw(atlas.load(inputs[0]))
            elif name in ("matched_peaks", "suffix_effects", "seed_patches"):
                draw = getattr(transfer_plates, name)
                fig = draw(atlas.load(inputs[0]))
            elif name == "layer_fibers":
                draw = depth_plates.layer_fibers
                with np.load(
                    ROOT / "evidence" / inputs[1], allow_pickle=False
                ) as arrays:
                    fig = draw(atlas.load(inputs[0]), arrays)
            elif name == "layer_modes":
                draw = depth_plates.layer_modes
                fig = draw(atlas.load(inputs[0])["peak_rows"])
            elif name == "seed_replication":
                draw = depth_plates.seed_replication
                fig = draw(atlas.load(inputs[0]))
            elif name in audit_plots:
                draw = audit_plots[name]
                fig = draw(atlas.load(inputs[0]))
            else:
                draw = getattr(atlas, name)
                fig = draw(z) if inputs == SYNTH else draw()
            filename = name + ".png"
            label = "fig:" + name.replace("_", "-")
            fig.savefig(output / filename, facecolor="white")
            plt.close(fig)
            if name == "learning":
                used += [
                    str(p.relative_to(ROOT / "evidence"))
                    for p in sorted((ROOT / "evidence/training").glob("*-*.json"))
                ]
            registry[label] = {
                "figure_id": f"figure_{i:03}",
                "label": label,
                "filename": filename,
                "caption": caption,
                "generated_by": f"{draw.__module__}.{draw.__name__}",
                "metadata": {
                    "alt_text": alt,
                    "text_variables": {key: variables[key] for key in sorted(set(TOKEN.findall(
                        heading + " " + caption_template + " " + alt_template)))},
                    "templates": {"heading": heading, "caption": caption_template, "alt": alt_template},
                    "catalog_sha256": sha(CATALOG),
                    "inputs": {p: sha(ROOT / "evidence" / p) for p in used},
                    "figure_sha256": sha(output / filename),
                },
            }
            (ROOT / "docs/manuscript" / (section + ".md")).write_text(
                "```{=latex}\n"
                "\\Needspace{\\dimexpr0.5\\textheight+9\\baselineskip\\relax}\n"
                "```\n\n"
                f"## {heading}\n\n![{caption_template}](../../output/figures/{filename}){{#{label} width=100%}}\n"
            )
    (output / "figure_registry.json").write_text(json.dumps(registry, indent=2) + "\n")


if __name__ == "__main__":
    main()
