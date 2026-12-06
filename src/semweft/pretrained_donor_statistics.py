"""Paired statistics over crossed prompt families, clue blocks and matched donor contrasts."""
import numpy as np


def _mean(values, label):
    if values.size == 0:
        raise ValueError(f"The crossed donor design has no observations for {label}")
    return float(values.mean())


def effects(roster, data, audit):
    """Summarize matched donor edits by word, cut and arm, with family and clue deletions."""
    if not audit["arms"] or audit["arms"][-1] != "sham":
        raise ValueError("The final recorded arm must be the sham edit")
    held, donor_indices, logits = data["receivers"], data["donors"], data["logits"].astype(float)
    intact = data["intact"][held].astype(float)
    cuts, arms = audit["cuts"], audit["arms"]
    parts = [a.removeprefix("opposite_") for a in arms if a.startswith("opposite_")]
    families = np.array([roster[i]["family"] for i in held])
    concepts = np.array([roster[i]["contrast"] for i in held])
    clues = np.array([roster[i]["clue"] for i in held])
    donor_clues = np.array([[roster[j]["clue"] for j in row[:,0]] for row in donor_indices])
    senses = np.array([roster[i]["sense"] for i in held])
    sign = 1 - 2 * senses
    native = intact[:,0] - intact[:,1]
    n, ncuts = logits.shape[:2]
    paired = logits[:,:,:-1].reshape(n,ncuts,donor_indices.shape[1],len(arms)-1,2)
    paired = paired[...,0] - paired[...,1]
    sham = logits[:,:,-1,0] - logits[:,:,-1,1]
    rows, specificity = [], []
    fam_levels = sorted(set(families))
    clue_levels = sorted(set(clues))
    part_arms = {p: (arms.index("same_"+p), arms.index("opposite_"+p)) for p in parts}
    for word in ["all",*sorted(set(concepts))]:
        group = np.ones(n, dtype=bool) if word == "all" else concepts == word
        for j, d in enumerate(cuts):
            for k, arm in enumerate(arms):
                edited = (sham[group,j,None] if arm == "sham" else paired[group,j,:,k])
                base = native[group,None]
                signed = (edited-base)*sign[group,None]
                flips = (edited>=0) != (base>=0)
                # Positive means the first of the model's two target logits wins.
                correct = (edited >= 0) == (senses[group,None] == 0)
                rows.append(dict(cut=j,depth=d,contrast=word,arm=arm,n=int(edited.size),
                                 flip_count=int(flips.sum()),flip_rate=float(flips.mean()),
                                 mean_delta=float(signed.mean()),mean_abs_delta=float(np.abs(signed).mean()),
                                 accuracy=float(correct.mean())))
            for k, part in enumerate(parts):
                same, opp = part_arms[part]
                difference = (paired[:,j,:,opp]-paired[:,j,:,same]) * sign[:,None]
                family = {str(f):_mean(difference[group & (families==f)], f"{word}/{f}") for f in fam_levels}
                family_delete = {str(f):_mean(difference[group & (families!=f)], f"{word} without {f}") for f in fam_levels}
                clue_delete = {}
                crossed_delete = {}
                for clue in clue_levels:
                    include=(group & (clues!=clue))[:,None] & (donor_clues!=clue)
                    clue_delete[str(clue)]=_mean(difference[include], f"{word} without clue {clue}")
                    for family_id in fam_levels:
                        crossed = include & (families != family_id)[:,None]
                        crossed_delete[f"{family_id}/{clue}"]=float(difference[crossed].mean())
                specificity.append(dict(cut=j,depth=d,contrast=word,part=part,n=int(difference[group].size),
                                        mean=float(difference[group].mean()),family_means=family,
                                        family_delete=[min(family_delete.values()),max(family_delete.values())],
                                        clue_delete=[min(clue_delete.values()),max(clue_delete.values())],
                                        family_delete_means=family_delete,clue_delete_means=clue_delete,
                                        exploratory_family_and_clue_delete=crossed_delete))
    return dict(blocks=cuts[-1], cuts=cuts, n_receivers=len(held), n_donor_pairs=len(held)*donor_indices.shape[1],
                training_ranks=audit["calibration_ranks"], rows=rows, specificity=specificity)
