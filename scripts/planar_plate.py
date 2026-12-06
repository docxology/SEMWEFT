"""Terminal modal basins, bandwidth sensitivity and native-layer mode counts."""
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from semweft.figure_protocol import checkpoint_names


def planar_modes(result):
    names=checkpoint_names()
    rows=[(m,w,panels) for m,words in result["models"].items() for w,panels in words.items()]
    widths=result["widths"]
    col=widths.index(result["primary"])
    peak=max(m["density"] for _,_,p in rows for m in p[-1]["terminal"][col]["modes"])
    counts=[c["count"] for _,_,panels in rows for p in panels for c in p["depth"] if c]
    counts.extend(len(r["modes"]) for _,_,panels in rows for p in panels for r in p["terminal"])
    top=max(counts)
    colors=ListedColormap(plt.get_cmap("viridis")(np.linspace(.08,.95,top)))
    colors.set_bad("#d6d3ca")
    bounds=BoundaryNorm(np.arange(.5,top+1.5),top)
    fig,axes=plt.subplots(len(rows),3,figsize=(8.75,7.75),layout="constrained",
                          gridspec_kw={"width_ratios":[1.,1.,1.47]})
    codes=["E/E","E/L","L/E","L/L"]
    for row,(model,word,panels) in enumerate(rows):
        ax,bx,cx=axes[row]
        last=panels[-1]
        points=np.asarray(last["points"])
        h=result["primary"]
        l,u=points.min(0)-h,points.max(0)+h
        center=(l+u)/2
        span=max(u-l)
        x,y=[np.linspace(v-span/2,v+span/2,109) for v in center]
        xx,yy=np.meshgrid(x,y)
        f=np.mean(np.exp(-((xx[...,None]-points[:,0])**2+(yy[...,None]-points[:,1])**2)/(2*h*h)),axis=2)/(2*np.pi*h*h)
        fill=ax.contourf(xx,yy,f,levels=np.linspace(0,peak*1.0001,12),cmap="Greys",vmin=0,vmax=peak*1.15)
        for sense,marker,clr in [(0,"o","#007e73"),(1,"^","#d15a23")]:
            ax.scatter(*points[sense::2].T,s=16,marker=marker,color=clr,linewidth=.5,edgecolors="white")
        centers=np.array([m["xy"] for m in last["terminal"][col]["modes"]])
        ax.scatter(*centers.T,s=33,marker="x",color="white",linewidth=2.7)
        ax.scatter(*centers.T,s=33,marker="x",color="#8a1756",linewidth=1.25)
        ax.set(aspect="equal",ylabel=names[model]+"\n"+word+" · PC2 / SD")
        data=np.array([[len(r["modes"]) for r in p["terminal"]] for p in panels])
        bx.imshow(data,aspect="auto",interpolation="nearest",cmap=colors,norm=bounds)
        for i,p in enumerate(panels):
            for j,r in enumerate(p["terminal"]):
                fg="white" if data[i,j] <= .48*top else "#15281e"
                bx.text(j,i,str(data[i,j]),ha="center",va="center",fontsize=8,color=fg)
                if r["sense_matched_pair"]:
                    bx.add_patch(Rectangle((j-.41,i-.40),.82,.80,fill=False,lw=1.3,ec=fg))
        bx.set(xticks=range(len(widths)),xticklabels=[str(x) for x in widths],yticks=range(len(panels)),yticklabels=codes)
        depth=np.array([[r["count"] if r else np.nan for r in p["depth"]] for p in panels])
        im=cx.imshow(depth,aspect="auto",interpolation="nearest",cmap=colors,norm=bounds)
        ij=np.array([(i,j) for i,p in enumerate(panels) for j,r in enumerate(p["depth"]) if r and r["matched"]])
        if ij.size:
            cx.scatter(ij[:,1],ij[:,0],s=8,marker="o",fc="#202020",ec="white",linewidth=.4)
        end=depth.shape[1]-1
        cx.set(yticks=range(len(panels)),yticklabels=codes,xticks=[0,end//2,end])
        for a in (ax,bx,cx):a.tick_params(labelsize=7,pad=2,length=2)
        if row==0:
            ax.set_title("A   Terminal L/L density",fontsize=9.5,loc="left")
            bx.set_title("B   Modes by width",fontsize=9.5,loc="left")
            cx.set_title("C   Modes by native cut",fontsize=9.5,loc="left")
        if row==len(rows)-1:
            ax.set_xlabel("PC1 / calibration SD",fontsize=8.5)
            bx.set_xlabel("Width (calibration SD)",fontsize=8.5)
            cx.set_xlabel("Native cut",fontsize=8.5)
    fig.get_layout_engine().set(rect=(0,.095,1,.905))
    fig.legend(handles=[Line2D([],[],ls="",marker=m,color=c,label=t,ms=5) for m,c,t in
               [("o","#007e73","First sense"),("^","#d15a23","Second sense"),("x","#8a1756","Strict maximum")]],
               loc="lower left",bbox_to_anchor=(.013,.003),frameon=False,ncol=3,handletextpad=.3,
               columnspacing=.6,fontsize=7)
    cb=fig.colorbar(fill,cax=fig.add_axes([.08,.067,.21,.009]),orientation="horizontal",ticks=[0,peak])
    cb.ax.set_xticklabels(["0",f"{peak:.2f} / SD²"]);cb.ax.tick_params(labelsize=6.5,pad=1,length=2)
    cbar=fig.colorbar(im,cax=fig.add_axes([.50,.058,.45,.014]),orientation="horizontal",ticks=range(1,top+1))
    cbar.ax.tick_params(labelsize=6.5,pad=2,length=2)
    cbar.set_label("Detected strict maxima",fontsize=7.5,labelpad=1)
    return fig
