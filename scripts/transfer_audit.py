"""Independently enumerate all native peak decisions and matched donor contrasts."""
import argparse
from collections import Counter
from itertools import product

import numpy as np

from fiber_dose_analyze import publish
from fiber_dose_audit import audit_peaks
from transfer_analyze import RESULT
from transfer_io import DESIGN, MANIFEST, ROOT, read, sha, verify

AUDIT = "evidence/transfer_audit.json"


def recount():
    verify()
    design, results = read(ROOT/DESIGN),read(ROOT/RESULT)
    ch = design["held_clues"]
    counts = Counter()
    files = [DESIGN,MANIFEST,RESULT,"scripts/transfer_audit.py","scripts/fiber_dose_audit.py","src/semweft/peaks.py"]
    for model,rec in results["models"].items():
        source = f"evidence/transfer_{model}.npz"
        files.append(source)
        with np.load(ROOT/source,allow_pickle=False) as a:
            obs = dict(a)
        nfmt = len(design["held_formats"])
        for w,word in enumerate(design["words"]):
            report = rec["words"][word]
            counts.update(audit_peaks(design,obs["pc1"][w],report["peaks"]))
            if [p["cut"] for p in report["panels"]] != obs["cuts"].tolist():
                raise ValueError("Native cut order differs")
            for k,panel in enumerate(report["panels"]):
                subjects = list(product(range(nfmt),range(len(ch)),range(2),range(len(design["choices"][word])),range(2),range(len(ch)-1)))
                for name,first in (("fiber",0),("donor",2)):
                    rows = []
                    for f,c,s,p,o,j in subjects:
                        logits = obs["edited_logits"][w,f,c,s,p,o,k,j].astype(float)
                        same,opp = (logits[i,s]-logits[i,1-s] for i in (first,first+1))
                        rows.append((f,ch[c],obs["donor_clues"][c,j],p,opp-same,same*opp<0,same==0 or opp==0))
                    field = panel[name]
                    observed = [r[4] for r in rows]
                    pairs = [np.mean([r[4] for r in rows if r[3]==p]) for p in range(len(field["by_pair"]))]
                    joint = [np.mean([r[4] for r in rows if r[0]!=f and c not in (r[1],r[2])])
                             for f,c in product(range(nfmt),ch)]
                    np.testing.assert_allclose([*pairs,*joint,min(joint),max(joint),np.mean(observed)],
                                               [*field["by_pair"],*field["joint"],*field["joint_range"],field["mean"]],rtol=0,atol=1e-12)
                    if (len(rows),sum(r[5] for r in rows),sum(r[6] for r in rows)) != (field["n"],field["disagree"],field["ties"]):
                        raise ValueError("Independent winner and tie counts differ")
                    counts["recipient_donor_contrasts"] += len(rows)
                    counts["joint_omission_means"] += len(joint)
    return dict(schema=1, checks=dict(counts), inputs_sha256={p:sha(ROOT/p) for p in files})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    result = recount()
    publish(result,ROOT/AUDIT,check=p.parse_args().check)
    print(result["checks"])
