"""Show what a projection retains, using the registered synthetic lift."""
import numpy as np
from semweft.figure_protocol import LIFT_SCORE_AXIS

from graphical_abstract_style import CREAM, INK, MUTED, RUST, TEAL, band, grid, label, page, section


def system(data):
    fig = page()
    time = data["path_time"]
    first = data["path_fiber"][:, LIFT_SCORE_AXIS]
    second = data["path_other_fiber"][:, LIFT_SCORE_AXIS]
    gap = np.abs(first - second)
    midpoint = len(time) // 2
    constant = bool(np.allclose(gap, gap[midpoint], atol=1.e-12, rtol=0))
    band(fig,.018,.81,.964,.18)
    label(fig,.040,.965,"A hidden state has a displayed part and a residual",size=13,weight="bold")
    label(fig,.042,.913,r"$h=\bar h+Vb+Qz$",size=16)
    label(fig,.405,.925,r"$b=V^\top(h-\bar h)$",size=11,color=TEAL,weight="bold")
    label(fig,.405,.881,"Chart coordinates",size=8.3,color=MUTED)
    label(fig,.700,.925,r"$z=Q^\top(h-\bar h)$",size=10.5,color=RUST)
    label(fig,.700,.881,"Fiber coordinates",size=8.3,color=MUTED)
    label(fig,.042,.850,r"Fit center $\bar h$ and orthonormal chart basis $V$ on calibration states. $Q$ spans the orthogonal complement.",size=8.4)

    section(fig,.789,"Two hidden trajectories share this map","CONSTRUCTED PATHS")
    label(fig,.060,.732,"Projected occupation and flow",size=9.5,weight="bold")
    label(fig,.567,.732,"A score along the missing direction",size=9.5,weight="bold")
    ax=fig.add_axes([.082,.467,.366,.204])
    x, y = data["plane_x"], data["plane_y"]
    img=ax.imshow(data["occupation"],origin="lower",extent=(x.min(),x.max(),y.min(),y.max()),
                  cmap="cividis",aspect="auto")
    X,Y=np.meshgrid(x[::7],y[::7])
    U,V=data["current_x"][::7,::7],data["current_y"][::7,::7]
    active=np.hypot(U,V)>.20
    ax.quiver(X[active],Y[active],U[active],V[active],color="white",edgecolor=INK,linewidth=.25,
              scale=24,width=.0075,headwidth=3.6)
    ax.set(xlabel="Chart coordinate 1",ylabel="Chart coordinate 2",xticks=[-2,0,2],yticks=[-1,0,1])
    cb=fig.colorbar(img,cax=fig.add_axes([.095,.379,.34,.012]),orientation="horizontal",
                   ticks=[0,.15,.30])
    cb.ax.tick_params(labelsize=7,length=2,pad=1)
    cb.ax.set_xlabel("Time density per chart area",fontsize=7.7,labelpad=1)
    ax=fig.add_axes([.586,.467,.376,.204])
    ax.plot(time,first,color=TEAL,lw=1.5,label="Lift A")
    ax.plot(time,second,color=RUST,ls="--",lw=1.5,label="Lift B")
    ax.vlines(time[midpoint], first[midpoint],second[midpoint],color=INK,linestyle=":",lw=1.1)
    ax.scatter([time[midpoint]]*2,[first[midpoint],second[midpoint]],s=15,fc="white",ec=INK,zorder=5)
    ax.set(xlabel="Path time",ylabel=f"Fiber coordinate {LIFT_SCORE_AXIS+1}",xlim=(time[0],time[-1]))
    grid(ax)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.0),ncol=2,borderaxespad=0,
              handlelength=2.1,columnspacing=.9)
    label(fig,.571,.403,f"Midpoint score gap  {gap[midpoint]:.2f} units",size=8.6,weight="bold")
    label(fig,.571,.375,f"At t = {time[midpoint]:.2f}, the chart coordinates agree.",size=8.0,color=MUTED)

    section(fig,.312,"Read three different quantities from a trajectory")
    lefts=[.034,.365,.686]
    cards=[("Occupation",r"$\rho_\ell(u)$","Probability per unit chart\nlength or area."),
           ("Conditional score",r"$s_\ell(u)$","Kernel mean score near u.\nToken log-odds use nats."),
           ("Directed current",r"$J_\ell(u)$","Signed movement per time\nand unit chart volume.")]
    for x0,(name,symbol,detail) in zip(lefts,cards,strict=True):
        label(fig,x0,.247,name,weight="bold",size=9.4)
        label(fig,x0,.212,symbol,size=14,color=TEAL)
        label(fig,x0,.157,detail,size=8.3)
    band(fig,.018,.013,.964,.065,CREAM)
    label(fig,.038,.061,"Reversing the path and its durations preserves occupation and changes the sign of the current.",size=8.45)
    values={"fiber_score_axis":LIFT_SCORE_AXIS+1,"segments":int(len(time)-1),"midpoint_score_gap":float(gap[midpoint]),
            "constant_fiber_score_gap":float(gap[midpoint]) if constant else None,
            "time_at_midpoint":float(time[midpoint]),"base_at_midpoint":data["path_base"][midpoint].tolist(),
            "fiber_scores_at_midpoint":[float(first[midpoint]),float(second[midpoint])]}
    return fig, values
