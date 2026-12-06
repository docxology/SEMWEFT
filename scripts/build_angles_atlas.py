"""Build the portable calibrated-plane explorer without any external asset requests."""
import argparse
from pathlib import Path
import json
import sys
from hypertext import link_css
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from semweft.figure_protocol import checkpoint_names


def build(root=ROOT):
    evidence=json.loads((root/"evidence/angular_results.json").read_bytes())
    design=json.loads((root/"data/crossing_design.json").read_bytes())
    planar=json.loads((root/"evidence/planar_results.json").read_bytes())
    content=dict(study=evidence,planar=planar,names=checkpoint_names(),senses=design["senses"])
    page=(root/"scripts/angular_reader.html").read_text().replace("__PLANAR_JS__",(root/"scripts/planar_reader.js").read_text())
    return page.replace("__LINK_CSS__",link_css(root)).replace("__DATA__",json.dumps(content,allow_nan=False,separators=(",",":")).replace("<",r"\u003c"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    html=build()
    out=ROOT/"atlas/angles.html"
    if args.check:
        if out.read_text()!=html:raise ValueError("Angular reader differs")
    else:out.write_text(html)
