"""A paired view of training-time, seed-level and material-level accuracy gains."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm


def training_transfer(study):
    data = study["all_family_correct"]
    metadata = study["family_metadata"]
    families = sorted(data, key=lambda f:(metadata[f]["panel"]=="new",metadata[f]["genre"],f))
    updates = study["updates"]
    arms = study["arms"]
    refs = list(study["comparisons"])
    fig = plt.figure(figsize=(10.6,6.3))
    gs = fig.add_gridspec(2,3, width_ratios=[1.04,.88,1], wspace=.62, hspace=.58,
                          left=.081, right=.974, bottom=.12, top=.86)
    ink, teal, rust = "#243d46", "#137969", "#a4472c"
    fig.text(.082,.956,"Does a field objective generalize across grammar frames?",fontsize=14,color=ink,weight="bold")
    fig.text(.082,.908,"Accuracy is a full-vocabulary decision. Colors and symbols distinguish matched evaluation panels.",fontsize=9,color=ink)
    heat = []
    for i,ref in enumerate(refs):
        r = study["comparisons"][ref]
        diffs = {}
        for family in families:
            cube = np.asarray(data[family])
            diffs[family] = (cube[:,arms.index("field")]-cube[:,arms.index(ref)]) / metadata[family]["cases"]
        ax = fig.add_subplot(gs[i,0])
        ax.axhline(0,color="#919b9f",lw=.7)
        for panel, color, style, symbol in (("legacy",rust,"--","s"),("new",teal,"-","o")):
            selected = [arr for f,arr in diffs.items() if metadata[f]["panel"]==panel]
            means = np.mean(selected,axis=(0,1))*100
            ax.plot(updates,means,color=color,linestyle=style,marker=symbol,markersize=4,label=panel.title(),lw=1.55)
        ax.set_title(f"{'A' if i==0 else 'C'}   Field minus {ref}",loc="left",fontsize=10,weight="bold")
        ax.set(xlabel="Optimizer updates",ylabel="Mean gain (pp)",xticks=updates[1:])
        ax.legend(fontsize=7.7,frameon=False,loc="best")
        paired = fig.add_subplot(gs[i,1])
        paired.axvline(0,color="#919b9f",lw=.7)
        for j,seed in enumerate(study["seeds"]):
            old,new = [100*r[k]["numerators"][str(seed)]/r[k]["denominator"] for k in ("legacy","new")]
            paired.plot([old,new],[j,j],lw=1.1,color="#849494")
            paired.plot(old,j,ls="none",marker="s",ms=3.8,mfc="white",mec=rust)
            paired.plot(new,j,ls="none",marker="o",ms=4,color=teal)
        paired.set_title(f"{'B' if i==0 else 'D'}   Matched seeds",loc="left",fontsize=10,weight="bold")
        paired.set(yticks=range(len(study["seeds"])),yticklabels=study["seeds"],ylabel="Seed",
                   xlabel="Budget gain (pp)",ylim=(len(study["seeds"])-.5,-.5))
        weights = np.asarray(r["new"]["weights"],dtype=float)
        heat.append([100*float(diffs[f].mean(axis=0)@(weights/weights.sum())) for f in families])
        for chart in (ax,paired):
            chart.spines[["right","top"]].set_visible(False)
            chart.grid(axis="x",alpha=.14)
            chart.tick_params(labelsize=7.8)
    mat = np.asarray(heat).T
    scale = max(abs(mat.min()), abs(mat.max()), 1)
    hax = fig.add_subplot(gs[:,2])
    hax.imshow(mat,norm=TwoSlopeNorm(0,-scale,scale),cmap="RdBu",aspect="auto")
    for row in range(len(families)):
        for col in range(len(refs)):
            value = mat[row,col]
            hax.text(col,row,f"{value:+.1f}",ha="center",va="center",fontsize=8,
                     color="white" if abs(value)>.62*scale else ink)
    hax.set(yticks=range(len(families)),yticklabels=[f.replace("_"," ") for f in families],
            xticks=range(len(refs)),xticklabels=refs,xlabel="Reference objective")
    hax.tick_params(axis="y",labelsize=7.4)
    hax.tick_params(axis="x",labelsize=8)
    hax.set_title("E   Family gain (pp)",loc="left",fontsize=10,weight="bold")
    for i in range(1,len(families)):
        before,after = (metadata[families[k]] for k in (i-1,i))
        if before["panel"]!=after["panel"] or before["genre"]!=after["genre"]:
            hax.axhline(i-.5,color=ink,lw=1.7 if before["panel"]!=after["panel"] else .65)
    fig.text(.083,.025,"Family rows are grouped by panel (legacy, new), then genre (English, Python). Values integrate over actual update spacing.",
             size=8,color=ink)
    return fig
