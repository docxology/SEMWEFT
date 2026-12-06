"""Cross-check planar KDE candidates using independent lattice searches and derivatives."""
import argparse
import json
import math
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize, linear_sum_assignment
from scipy.spatial.distance import cdist

from planar_study import ROOT, read, sha, DESIGN, RESULT
from semweft.planar_modes import fit_modes

AUDIT="evidence/planar_audit.json"


def direct(points, query, h):
    delta=(points-query)/h
    value=np.exp(-.5*(delta[:,0]**2+delta[:,1]**2))
    return float(value.mean()/(2*math.pi*h*h)), value


def optimize_candidates(points,h,side):
    """Discover peaks on a regular density raster, then refine by independent BFGS."""
    lo,hi=points.min(0)-h,points.max(0)+h
    u,v=(np.linspace(lo[j],hi[j],side) for j in range(2))
    xx,yy=np.meshgrid(u,v)
    density=np.zeros_like(xx)
    for x,y in points:
        density+=np.exp(-((xx-x)**2+(yy-y)**2)/(2*h*h))
    mask=(density==maximum_filter(density,size=3,mode="constant"))
    seeds=np.column_stack([xx[mask],yy[mask]])
    def objective(p):
        d=(points-p)/h
        logw=-.5*(d[:,0]**2+d[:,1]**2)
        w=np.exp(logw-logw.max())
        neglog=-logw.max()-np.log(w.mean())+np.log(2*math.pi*h*h)
        grad=np.sum(w[:,None]*(p-points),axis=0)/(w.sum()*h*h)
        return neglog, grad
    found=[]
    raster_count=0
    for index,s in enumerate(np.concatenate((seeds,points))):
        result=minimize(objective,s,method="BFGS",jac=True,options=dict(gtol=1e-9,maxiter=300))
        if np.linalg.norm(result.jac)*h>1e-6: raise ValueError("Unresolved BFGS peak")
        if not any(np.linalg.norm(result.x-p)<h*1e-5 for p in found):
            found.append(result.x)
        if index+1==len(seeds):raster_count=len(found)
    return np.array(found),raster_count


def correspondence(first,second,tol):
    if len(first)!=len(second):raise ValueError(f"Mode counts differ: {len(first)}, {len(second)}")
    dist=cdist(first,second)
    i,j=linear_sum_assignment(dist)
    error=float(dist[i,j].max())
    if error>tol:raise ValueError(f"Unmatched mode location: {error}")
    return error


def audit(root=ROOT):
    config=read(root/DESIGN)
    sr=read(root/RESULT)
    cfg=config["audit"]
    theta=np.radians(cfg["rotation_degrees"])
    rot=np.asarray([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    totals=dict(terminal_fields=0,omissions=0,terminal_maxima=0,terminal_assignments=0,fields_with_additional_observation_seed_modes=0,coarse_grid_search_undercount=0)
    errors=dict(independent_location_sd=0.,rotated_location_sd=0.,relative_density=0.,
                scaled_gradient=0.,scaled_hessian_eigenvalue=0.)
    for words in sr["models"].values():
        for panels in words.values():
            for panel in panels:
                points=np.array(panel["points"])
                for h,field in zip(sr["widths"],panel["terminal"],strict=True):
                    peaks=np.array([r["xy"] for r in field["modes"]])
                    direct_peaks,raster_count=optimize_candidates(points,h,cfg["independent_grid_side"])
                    totals["fields_with_additional_observation_seed_modes"]+=int(raster_count<len(direct_peaks))
                    coarse,_=optimize_candidates(points,h,cfg["coarse_grid_side"])
                    totals["coarse_grid_search_undercount"]+=int(len(coarse)<len(direct_peaks))
                    errors["independent_location_sd"]=max(errors["independent_location_sd"],
                        correspondence(peaks,direct_peaks,h*cfg["position_tol"]))
                    rotation=fit_modes(np.einsum("ij,kj->ki",rot,points),h,
                                       **{**config["solver"],"grid_side":cfg["grid_side"]})
                    recovered=np.einsum("ij,ki->kj",rot,np.array([m["xy"] for m in rotation["modes"]]))
                    errors["rotated_location_sd"]=max(errors["rotated_location_sd"],
                        correspondence(peaks,recovered,h*cfg["position_tol"]))
                    # Independent sample-by-sample recurrence, then match its basin spatially.
                    for j,start in enumerate(points):
                        x=start.copy()
                        for _ in range(config["solver"]["max_steps"]):
                            _,w=direct(points,x,h)
                            updated=(w[:,None]*points).sum(0)/w.sum()
                            if np.linalg.norm(x-updated)<=h*config["solver"]["step_tol"]:
                                break
                            x=updated
                        dist=np.linalg.norm(peaks-x,axis=1)
                        if dist.min()>h*cfg["position_tol"] or int(dist.argmin())!=field["assignment"][j]:
                            raise ValueError("Observed start assignment differs")
                    for node in field["modes"]:
                        q=np.array(node["xy"])
                        density,_=direct(points,q,h)
                        errors["relative_density"]=max(errors["relative_density"],abs(density-node["density"])/density)
                        step=h*cfg["derivative_step"]
                        def logf(i,j):
                            return math.log(direct(points,q+step*np.array([i,j]),h)[0])
                        f=logf(0,0)
                        ax,bx,ay,by=[logf(i,j) for i,j in [(1,0),(-1,0),(0,1),(0,-1)]]
                        gradient=np.array([ax-bx,ay-by])/(2*step)
                        cross=(logf(1,1)-logf(1,-1)-logf(-1,1)+logf(-1,-1))/4
                        hess=np.array([[ax+bx-2*f,cross],[cross,ay+by-2*f]])/step**2
                        ev=np.linalg.eigvalsh(hess)
                        if ev[-1]>=0:raise ValueError("Finite differences do not verify a maximum")
                        errors["scaled_gradient"]=max(errors["scaled_gradient"],h*float(np.linalg.norm(gradient)))
                        errors["scaled_hessian_eigenvalue"]=max(errors["scaled_hessian_eigenvalue"],
                            h*h*float(np.max(abs(ev-node["log_curvature"]))))
                    totals["terminal_fields"]+=1
                    totals["terminal_maxima"]+=len(peaks)
                    totals["terminal_assignments"]+=len(points)
                nf,nc=len(panel["formats"]),len(panel["clues"])
                for o in panel["omissions"]:
                    f=panel["formats"].index(o["format"]);c=panel["clues"].index(o["clue"])
                    subset=points.reshape(nf,nc,2,2)[np.ix_(np.arange(nf)!=f,np.arange(nc)!=c)].reshape(-1,2)
                    found,_=optimize_candidates(subset,sr["primary"],cfg["independent_grid_side"])
                    if o["count"]!=len(found):raise ValueError("Omitted panel maxima differ")
                    totals["omissions"]+=1
    if errors["relative_density"]>1e-11 or errors["scaled_gradient"]>1e-6 or errors["scaled_hessian_eigenvalue"]>1e-5:
        raise ValueError(f"Density or derivative discrepancy {errors}")
    return dict(schema=1,sources={p:sha(root/p) for p in (RESULT,DESIGN,"scripts/planar_audit.py")},
                comparisons=totals,max_discrepancies=errors)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=audit()
    if args.check:
        if read(ROOT/AUDIT)!=result:raise ValueError("Independent modal audit differs")
    else:
        (ROOT/AUDIT).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
