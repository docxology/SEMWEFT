"""Pair classifier-free field training and shuffled supervision at each coefficient."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def training_weights(study):
    fig,axes=plt.subplots(2,2,figsize=(9.4,6.1),layout="constrained")
    palette={"legacy":"#9e5431","new":"#1c7067"}
    weights=study["weights"]
    x=np.arange(len(weights))
    for panel,rec in study["panels"].items():
        color=palette[panel]
        offset=-.035 if panel=="legacy" else .035
        for key,style,marker in (("field_gain","-","o"),("shuffled_gain","--","s")):
            values=[100*row[key]["mean"] for row in rec["curves"]]
            axes[0,0].plot(x+offset,values,ls=style,marker=marker,ms=4,color=color)
        spec=[row["specificity"] for row in rec["curves"]]
        for j,row in enumerate(spec):
            axes[0,1].plot([x[j]+offset]*2,np.array(row["bootstrap_95"])*100,color=color,lw=2)
        axes[0,1].plot(x+offset,[100*r["mean"] for r in spec],color=color,marker="o",ms=4)
    for ax,title,ylabel in zip(axes[0],["A   Gain over ordinary training","B   Benefit of correct field labels"],
                               ["Accuracy gain (pp)","True − shuffled (pp)"]):
        ax.set(xticks=x,xticklabels=[f"{w:g}" for w in weights],ylabel=ylabel,xlabel="Auxiliary coefficient")
        ax.set_title(title,fontsize=10,loc="left")
        ax.axhline(0,ls=":",color="#555",lw=.8)
    handles=[Line2D([],[],color=c,lw=2,label=k.capitalize()+" frames") for k,c in palette.items()]
    axes[0,1].legend(handles=handles,loc="best",fontsize=7,frameon=False)
    axes[0,0].legend(handles=[Line2D([],[],color="#333",marker=m,ls=ls,label=n)
                              for n,m,ls in [("True labels","o","-"),("Shuffled labels","s","--")]],
                     loc="best",fontsize=7,frameon=False)
    comparisons=study["panels"][study["primary_panel"]]["adjacent"]
    ax=axes[1,0]
    for j,row in enumerate(comparisons):
        nums=np.array([row["numerators"][str(s)] for s in study["seeds"]])
        vals=100*nums/row["denominator"]
        ax.plot(vals,j+np.linspace(-.13,.13,len(vals)),ls="",marker="o",mfc="white",mec="#1c7067",ms=4)
        ax.plot(np.array(row["bootstrap_95"])*100,[j-.22]*2,color="#273e46",lw=2)
        ax.plot(100*row["mean"],j-.22,marker="D",ms=4,color="#273e46")
    ax.axvline(0,ls=":",color="#555",lw=.8)
    ax.set(yticks=range(len(comparisons)),yticklabels=[f"{r['low']:g} → {r['high']:g}" for r in comparisons],
           ylim=(-.44,len(comparisons)-.62),xlabel="Change in label-specific benefit (pp)")
    ax.set_title("C   Paired changes on new frames",fontsize=10,loc="left")
    ax=axes[1,1]
    metric=np.asarray(study["train"]["field_mmd2"])[:,:,-1].mean(axis=0)
    for arm,idx,ls,m in (("True labels",slice(1,None,2),"-","o"),("Shuffled",slice(2,None,2),"--","s")):
        vals=metric[idx]
        ax.plot(np.arange(len(weights)+1),[metric[0],*vals],marker=m,ls=ls,label=arm,ms=4)
    ax.set(xticks=np.arange(len(weights)+1),xticklabels=["0",*[f"{w:g}" for w in weights]],
           xlabel="Auxiliary coefficient",ylabel="Classwise field discrepancy")
    ax.set_title("D   Training-field discrepancy at final update",fontsize=10,loc="left")
    ax.legend(loc="best",frameon=False,fontsize=7)
    for ax in axes.flat:
        ax.grid(axis="y",lw=.4,alpha=.4)
        ax.tick_params(labelsize=8)
        ax.spines[["top","right"]].set_visible(False)
    return fig
