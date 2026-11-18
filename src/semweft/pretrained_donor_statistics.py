"""Paired statistics over crossed prompt families, clue blocks and matched donor contrasts."""
import numpy as np


def effects(roster, data, audit):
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
                same, opp = arms.index("same_"+part), arms.index("opposite_"+part)
                difference = (paired[:,j,:,opp]-paired[:,j,:,same]) * sign[:,None]
                family = {str(f):float(difference[group & (families==f)].mean()) for f in sorted(set(families))}
                family_delete = {str(f):float(difference[group & (families!=f)].mean()) for f in sorted(set(families))}
                clue_delete = {}
                crossed_delete = {}
                for clue in sorted(set(clues)):
                    include=(group & (clues!=clue))[:,None] & (donor_clues!=clue)
                    clue_delete[str(clue)]=float(difference[include].mean())
                    for family_id in sorted(set(families)):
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
