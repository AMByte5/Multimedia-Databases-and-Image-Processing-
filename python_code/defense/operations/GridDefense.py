"""Estimate and remove piecewise-constant RGB tile offsets from grid-query attacks.

Uses robust observed seam differences and a regularized least-squares solve.
It never reads a clean reference, source image or model predictions.
"""
import numpy as np
from .DefenseImageUtils import ImageDefense
from .JpegDefense import JpegDefense

def repair(rgb, grid_size=32):
    h,w=rgb.shape[:2]; gh,gw=min(grid_size,h),min(grid_size,w)
    ys=np.ceil(np.arange(gh+1)*h/gh).astype(int)
    xs=np.ceil(np.arange(gw+1)*w/gw).astype(int)
    row=[];col=[];vals=[];delta=[];eq=0
    for gy in range(gh):
        for gx in range(gw):
            a=gy*gw+gx
            if gx+1<gw:
                x=xs[gx+1]; y0,y1=ys[gy],ys[gy+1]
                diff=rgb[y0:y1,x].astype(float)-rgb[y0:y1,x-1].astype(float)
                delta.append(np.median(diff,axis=0));row.extend([eq,eq]);col.extend([a,a+1]);vals.extend([-1,1]);eq+=1
            if gy+1<gh:
                y=ys[gy+1]; x0,x1=xs[gx],xs[gx+1]
                diff=rgb[y,x0:x1].astype(float)-rgb[y-1,x0:x1].astype(float)
                delta.append(np.median(diff,axis=0));row.extend([eq,eq]);col.extend([a,a+gw]);vals.extend([-1,1]);eq+=1
    delta=np.array(delta)
    ri=np.array(row);ci=np.array(col);vv=np.array(vals)
    def multiply(x):
        edge=np.zeros((eq,3));np.add.at(edge,ri,vv[:,None]*x[ci])
        result=np.zeros_like(x);np.add.at(result,ci,vv[:,None]*edge[ri])
        return result+.04**2*x
    rhs=np.zeros((gh*gw,3));np.add.at(rhs,ci,vv[:,None]*delta[ri])
    solution=np.zeros_like(rhs);residual=rhs.copy();direction=residual.copy();rr=(residual*residual).sum(axis=0)
    for _ in range(250):
        product=multiply(direction);alpha=rr/np.maximum((direction*product).sum(axis=0),1e-20)
        solution+=alpha*direction;residual-=alpha*product
        new_rr=(residual*residual).sum(axis=0)
        if new_rr.max()<1e-8:break
        direction=residual+(new_rr/np.maximum(rr,1e-20))*direction;rr=new_rr
    offsets=solution.reshape(gh,gw,3)
    offsets=np.clip(offsets,-32,32)
    iy=np.minimum(np.arange(h)*gh//h,gh-1);ix=np.minimum(np.arange(w)*gw//w,gw-1)
    return np.clip(np.rint(rgb.astype(float)-offsets[iy[:,None],ix[None,:]]),0,255).astype(np.uint8)


class GridDefense(ImageDefense):
    def apply(self, rgb):
        return JpegDefense(75).apply(repair(rgb))
