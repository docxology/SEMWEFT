"""Peak robustness, order-averaged attribution, and joint response at each intervention cut."""
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import numpy as np

from semweft.figure_protocol import checkpoint_names


def component_interactions(study):
    names=checkpoint_names()
    specs=[(model,word,r) for model,m in study["models"].items() for word,r in m["words"].items()]
    fig, axes=plt.subplots(len(specs),3,figsize=(8.8,6.7),layout="constrained",
                           gridspec_kw={"width_ratios":[1.07,1.1,1.]})
    teal,rust,ink="#00766c","#a64c29","#253748"
    palette=ListedColormap(["#e6e4db","#74889a","#edb26e","#137d70"])
    for row,(model,word,r) in enumerate(specs):
        geo,allocation,interaction=axes[row]
        metadata=study["models"][model]
        depth=np.asarray(metadata["cuts"])
        peak=r["peaks"]
        levels=sorted({c["bandwidth"] for c in peak["cells"]})
        matrix=np.zeros((len(levels),metadata["blocks"]+1))
        for c in peak["cells"]:
            flags=c["drop_family"]+c["drop_clue"]+c["drop_joint"]
            matrix[levels.index(c["bandwidth"]),c["depth"]]=(0 if c["full"] is None else
                1 if not c["full"] else 3 if all(flags) else 2)
        geo.imshow(matrix,aspect="auto",interpolation="none",vmin=-.5,vmax=3.5,cmap=palette)
        geo.set(ylabel=names[model]+" · "+word,yticks=np.arange(len(levels)),yticklabels=[f"{h:g}" for h in levels],
                xticks=[0,metadata["blocks"]//2,metadata["blocks"]])
        curves=r["panels"]
        for name,color,style,marker in (("whole",ink,"-","o"),("chart_allocation",teal,"--","^"),("fiber_allocation",rust,":","s")):
            allocation.plot(depth,[p[name]["mean"] for p in curves],c=color,ls=style,marker=marker,
                            ms=3.4,lw=1.2,mfc="white" if name!="whole" else color)
        for side, color, marker in (("same",teal,"o"),("opposite",rust,"^")):
            signed=[p["interaction"]["mean_"+side] for p in curves]
            magnitude=[p["interaction"]["mean_abs_"+side] for p in curves]
            interaction.plot(depth,signed,c=color,marker=marker,ms=3,lw=1.1)
            interaction.plot(depth,magnitude,c=color,marker=marker,ms=3,lw=.9,ls=":",mfc="white")
        for ax in (allocation,interaction):
            ax.set_xticks(depth)
            ax.axhline(0,color="#7f8787",lw=.6,zorder=0)
            ax.grid(axis="y",alpha=.21)
        for ax in axes[row]:
            ax.tick_params(labelsize=7,length=2)
        if row==0:
            for ax,title in zip(axes[row],("A   Anchor peaks","B   Opposite − same (nats)","C   Within-donor interaction (nats)"),strict=True):
                ax.set_title(title,loc="left",fontsize=9.1)
        if row==len(specs)-1:
            geo.set_xlabel("Native lexical cut")
            for ax in (allocation,interaction):ax.set_xlabel("Intervention cut")
    handles=[Line2D([],[],c=c,ls=ls,marker=m,label=t,ms=4) for c,ls,m,t in (
        (ink,"-","o","Whole effect"),(teal,"--","^","Chart allocation"),(rust,":","s","Fiber allocation"),
        (teal,"-","o","Same donor"),(rust,"-","^","Opposite donor"),("#5d6365",":","o","Mean absolute"))]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.006),ncol=6,fontsize=7,
               frameon=False,handlelength=1.5,columnspacing=.9)
    fig.get_layout_engine().set(rect=(0,.052,1,.948))
    return fig
