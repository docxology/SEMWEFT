"""Calibrated point clouds and angular incidence across the material crossing."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from semweft.figure_protocol import checkpoint_names


def angular_fields(report):
    names = checkpoint_names()
    specs = [(model,word,panels) for model,by_word in report["models"].items() for word,panels in by_word.items()]
    fig,axes=plt.subplots(len(specs),3,figsize=(8.75,7.5),layout="constrained",
                          gridspec_kw={"width_ratios":[1.,1.28,1.22]})
    n=report["directions"]
    degree_step = 180 / n
    angles = np.arange(n) * degree_step
    angular_ticks = angles[np.unique([0, n//4, n//2, 3*n//4, n-1])]
    angular_extent = (-degree_step / 2, 180 - degree_step / 2, 3.5, -.5)
    codes=["E/E","E/L","L/E","L/L"]
    for i,(model,word,panels) in enumerate(specs):
        plane,angular,depth=axes[i]
        pts=np.asarray(panels[-1]["terminal_points"])
        lim=max(2.5,abs(pts).max()*1.15)
        axis=np.linspace(-lim,lim,75)
        xx,yy=np.meshgrid(axis,axis)
        bw=report["width"]
        density=np.exp(-((xx[:,:,None]-pts[:,0])**2+(yy[:,:,None]-pts[:,1])**2)/(2*bw**2)).mean(2)/(2*np.pi*bw**2)
        plane.contourf(xx,yy,density,levels=8,cmap="Greys",alpha=.52)
        plane.plot(pts.reshape(-1,2,2)[:,:,0].T,pts.reshape(-1,2,2)[:,:,1].T,color="#887f74",lw=.5,alpha=.63)
        for group,marker,color in [(0,"o","#06776f"),(1,"^","#ac461c")]:
            plane.scatter(*pts[group::2].T,marker=marker,color=color,edgecolors="white",linewidths=.45,s=18,zorder=3)
        plane.set(aspect="equal",xlim=(-lim,lim),ylim=(-lim,lim),ylabel=f"{names[model]}\n{word} · PC2 / SD")
        terminal=np.asarray([p["cuts"][-1]["passes"] for p in panels],dtype=int)
        angular.imshow(terminal,extent=angular_extent,aspect="auto",cmap="BuGn",interpolation="nearest",vmin=-.15,vmax=1.12)
        angular.set(yticks=range(4),yticklabels=codes,xticks=angular_ticks)
        values=np.array([[sum(c["passes"])/n if c else np.nan for c in p["cuts"]] for p in panels])
        colors=plt.get_cmap("viridis").copy()
        colors.set_bad("#c8c3bc")
        depth.imshow(values,aspect="auto",interpolation="none",vmin=0,vmax=1,cmap=colors)
        last=values.shape[1]-1
        depth.set(yticks=range(4),yticklabels=codes,xticks=[0,last//2,last])
        for ax in (plane,angular,depth):
            ax.tick_params(labelsize=7,length=2)
        if i==0:
            plane.set_title("A   L/L terminal field",fontsize=10,loc="left")
            angular.set_title("B   Terminal peak by angle",fontsize=10,loc="left")
            depth.set_title("C   Share of directions passing",fontsize=10,loc="left")
        if i==len(specs)-1:
            plane.set_xlabel("PC1 / calibration SD")
            angular.set_xlabel("Direction in whitened plane (°)")
            depth.set_xlabel("Native cut")
    fig.get_layout_engine().set(rect=(0,.07,1,.93))
    fig.legend(handles=[
        Line2D([],[],marker="o",linestyle="",color="#06776f",label="First sense"),
        Line2D([],[],marker="^",linestyle="",color="#ac461c",label="Second sense"),
        Patch(facecolor=plt.get_cmap("BuGn")(.15/1.27),edgecolor="#a2afa3",label="Peak fails"),
        Patch(facecolor=plt.get_cmap("BuGn")(1.15/1.27),label="Peak passes"),
    ], loc="lower left",bbox_to_anchor=(.02,.007),frameon=False,ncol=4,fontsize=7.2,
        handlelength=1.15,columnspacing=1.15)
    color_axis=fig.add_axes([.66,.047,.29,.010])
    cb=fig.colorbar(depth.images[-1],cax=color_axis,orientation="horizontal",ticks=[0,.5,1])
    cb.ax.tick_params(labelsize=7,length=2)
    return fig
