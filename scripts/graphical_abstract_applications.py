"""Use the installed analysis API and the exact-interval training comparisons as worked examples."""
from itertools import cycle

import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from graphical_abstract_style import INK, MUTED, PLUM, RUST, TEAL, band, grid, label, page, section
from semweft.analysis import analyze
from semweft.analysis_config import config_from_mapping

NAMES = {"center": "Fixed center", "plane_classifier": "Plane classifier"}
SHOWN = (("center", "field"), ("center", "ordinary"), ("plane_classifier", "field"), ("plane_classifier", "ordinary"))


def applications(trajectories, profile, validation, controls, plane):
    fig=page()
    report=analyze(trajectories,config_from_mapping(profile))
    summary=report["summary"]
    paths=[p for p in report["trajectories"] if p["contributes"]]
    band(fig,.018,.893,.964,.096)
    label(fig,.040,.973,"Map a new set of trajectories",size=12.9,weight="bold")
    label(fig,.041,.938,"Give each ordered path a split, state vectors, an observation clock and a scalar score.\nFit coordinates on whole training paths. Estimate the fields on held-out paths.",size=8.6)

    section(fig,.876,"Inspect the packaged synthetic example","ANALYZE  →  PLOT")
    label(fig,.056,.824,"Conditional score (affine units)",size=9.65,weight="bold")
    label(fig,.548,.824,"Fiber contribution along each path",size=9.65,weight="bold")
    ax=fig.add_axes([.080,.622,.355,.160])
    xs,ys=map(np.asarray,report["axes"])
    scores=np.asarray(report["fields"]["intensity"],dtype=float)
    field=np.ma.masked_where(~np.asarray(report["fields"]["supported"]),scores)
    limit=np.max(np.abs(field.compressed()))
    img=ax.pcolormesh(xs,ys,field,shading="nearest",cmap="RdBu_r",norm=TwoSlopeNorm(0,-limit,limit),rasterized=True)
    ax.set_facecolor("#EFF1EF")
    ax.set(xlabel="Training PC 1",ylabel="Training PC 2",xticks=[-2,0,2],yticks=[-1,0,1])
    cb=fig.colorbar(img,cax=fig.add_axes([.450,.630,.011,.144]),orientation="vertical")
    cb.set_ticks([-limit,0,limit],labels=[f"{-limit:.1f}","0",f"{limit:.1f}"])
    cb.ax.tick_params(pad=1,labelsize=7.0)
    ax=fig.add_axes([.580,.622,.365,.160])
    traces = list(zip(paths, cycle(("-", "--", "-.")), cycle((TEAL, RUST, PLUM))))
    for path,style,color in traces:
        ax.plot(path["times"],path["fiber_contribution"],ls=style,color=color,lw=1.5)
    ax.axhline(0,color=MUTED,lw=.7)
    ax.set(xlabel="Supplied path time",ylabel="Affine score units")
    grid(ax)
    fig.legend(handles=[Line2D([],[],color=c,ls=s,lw=1.8,label=p["id"]) for p,s,c in
                        traces],
               loc="center",bbox_to_anchor=(.758,.553),ncol=3,fontsize=7.5,columnspacing=.68,
               handlelength=1.6,handletextpad=.35)
    label(fig,.040,.565,f"Colored cells meet the support rule\n({summary['supported_cells']:,} of {summary['grid_cells']:,}). Gray marks low support.",size=7.8,color=MUTED)

    levels={c["level"] for record in (controls,plane) for c in record["contrasts"]}
    levels|={c["endpoint"]["level"] for c in validation["panels"]["test"]["contrasts"]}
    if len(levels)!=1:
        raise ValueError("The training comparisons use different interval levels")
    level=f"{100*levels.pop():g}%"
    section(fig,.512,"What does field training buy?","PAIRED SEED DIFFERENCES")
    label(fig,.040,.468,"Each row compares two decoder-training objectives on the same seeds. Open circles are seeds, diamonds\n"
          f"are means and bars are exact {level} intervals. Positive values favor the first objective; teal and rust\n"
          "intervals lie wholly above or below zero, and gray ones cross it.",size=8.0,color=MUTED)
    test=validation["panels"]["test"]
    facets=(
        ("Validation grammar",f"Accuracy averaged over training · {len(validation['seeds'])} seeds · {test['n']} test cases",
         [(f"Field − {c['reference']}",[100*v for v in c["integrated"]],c) for c in test["contrasts"]]),
        ("Matched training controls",f"Accuracy at the last update · {len(controls['seeds'])} seeds · {controls['evaluated']} held cases",
         [(f"{NAMES[c['candidate']]} − {c['reference']}",[100*d/record["evaluated"] for d in c["count_differences"]],c)
          for record in (controls,plane) for c in record["contrasts"] if (c["candidate"],c["reference"]) in SHOWN]),
    )
    if plane["seeds"]!=controls["seeds"] or plane["evaluated"]!=controls["evaluated"]:
        raise ValueError("The plane control and the training controls use different seeds or cases")
    reported={}
    tops=(.372,.248)
    heights=(.062,.164)
    for (title,subtitle,rows),top,height in zip(facets,tops,heights,strict=True):
        ax=fig.add_axes([.285,top-height,.655,height])
        label(fig,.040,top+.026,title,size=8.8,weight="bold")
        fig.text(.94,top+.024,subtitle,ha="right",va="top",fontsize=7.2,color=MUTED)
        ax.axvline(0,color=INK,lw=.8,ls=":")
        ys=np.arange(len(rows))[::-1].astype(float)
        for y,(name,seeds,c) in zip(ys,rows,strict=True):
            seeds=np.asarray(seeds)
            if not np.isclose(seeds.mean(),100*c["mean"]):
                raise ValueError(f"Published {name} mean differs from its seed differences")
            low,high=(100*v for v in c["interval"])
            col=RUST if high<0 else TEAL if low>0 else MUTED
            # Seeds sit above the interval; a fixed index offset separates tied values without moving them along x.
            jitter=.13*((np.arange(len(seeds))%5)-2)/2
            ax.scatter(seeds,y+.2+jitter,s=8,fc="white",ec=col,lw=.55,alpha=.85,zorder=2)
            ax.plot([low,high],[y-.16,y-.16],lw=2.8,color=col,solid_capstyle="butt",zorder=3)
            ax.plot(100*c["mean"],y-.16,marker="D",ms=5.2,color=col,mec="white",mew=.6,zorder=4)
            reported[name]={"mean_pp":float(100*c["mean"]),"exact_interval_pp":[float(low),float(high)],"seeds":len(seeds)}
        reach=1.08*max(abs(np.concatenate([np.asarray(r[1]) for r in rows])))
        ax.set(yticks=ys,ylim=(-.6,len(rows)-.4),xlim=(-reach,reach))
        ax.set_yticklabels([r[0] for r in rows],fontsize=7.6)
        ax.tick_params(axis="y",length=0)
        ax.spines["left"].set_visible(False)
        grid(ax,"x")
    ax.set_xlabel("Difference in held-out accuracy (percentage points)")
    return fig, {"analysis_example":summary,"training_comparisons":reported}
