"""Populate terminal-normalizer statements and supplemental rows from measured logits."""
import json
from paper_metadata_values import model_names
INPUTS=("evidence/terminal_components.json","evidence/terminal_components_audit.json","data/publication.yaml","data/causal_protocol.json")


def values(root):
    source,audit=(json.loads((root/p).read_bytes()) for p in INPUTS[:2])
    names=model_names(root)
    maximum=0.; cases=flips=closure_flips=0;table=[]
    for m,by_word in source["models"].items():
        for word,groups in by_word.items():
            for item in groups:
                maximum=max(maximum,item["max_abs_closure"])
                cases+=item["n"];flips+=item["strict_disagreement"]
                closure_flips+=audit["models"][m][word][item["donor"]]["closure_corrected_sign_changes"]
                table.append(f"| {names[m]['short']} | *{word}* | {item['donor']} | {item['mean']['interaction']:+.4f} | "
                             f"{item['mean_abs_interaction']:.4f} | {item['strict_disagreement']}/{item['n']} | "
                             f"{item['max_abs_closure']:.6f} |")
    return dict(RMS_N=f"{cases:,}",RMS_REVERSE=f"{flips:,}",RMS_MAX=f"{maximum:.6f}",RMS_STABLE=str(closure_flips),
                RMS_TABLE="\n".join(table))
