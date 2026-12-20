"""Rank-preserving probability adjustment, validation, error decomposition, and stress tests."""
from pathlib import Path
import numpy as np
from scipy.special import ndtri,expit

def structural(z,n):
    au,ad,sig,slope,bias=z['params'][:5]
    au,ad,sig,slope=np.clip([au,ad,sig,slope],[1e-4,0,0,.1],[8.,8.,.35,6.])
    u,v=z['u'].astype('float64'),z['d'].astype('float64')
    A=au*np.sqrt(3)*np.abs(np.clip(u,-.999999,.999999))+ad*np.abs(v)
    scale=np.sqrt(n/(1.+3*au**2*sig**2*n))
    scores=A*scale[:,None]; ranks=np.arange(1,A.shape[1]+1)
    crit=-ndtri(.025*ranks/len(ranks))
    idx=np.maximum(((np.sort(scores,axis=1)[:,::-1]>crit)*ranks).max(1),1)
    p=expit(slope*(scores-crit[idx-1,None])+bias)
    return np.clip(p,1e-7,1.-1e-7),A

def moments(p,y,mask):
    count=mask.sum(1)
    assert np.all(count>0)
    m=(p*mask).sum(1)/count
    mu=(y*mask).sum(1)/count
    var=(p*p*mask).sum(1)/count-m*m
    cov=(p*y*mask).sum(1)/count-m*mu
    return np.array([m,mu,var,cov])
def adjust(p,m,a,b,r):
    assert a>0 and b>=0 and a+b<=1.00000000001
    return a*p+b*r+max(0.,1-a-b)*m[:,None]
def errors(stats,a=1.,b=0.,r=0.):
    m,y,v,c=stats
    rate=((1-b)*m+b*r-y)**2
    alloc=y*(1-y)+a*a*v-2*a*c
    return np.stack((rate+alloc,rate,alloc))
def choose(stats,groups):
    lev=np.unique(groups)
    refs=np.array([stats[1,groups==i].mean() for i in lev])
    grid=[]
    for i in range(10,0,-1):
        for j in range(11-i):
            a=i/10;b=j/10
            risks=[errors(stats[:,groups==l],a,b,np.delete(refs,k).mean())[0].mean() for k,l in enumerate(lev)]
            grid.append([a,b,*risks,np.mean(risks)])
    choice=min(grid,key=lambda row:row[-1])
    return [*choice[:2],float(refs.mean())],np.asarray(grid)

def weights(pert,context=None,reps=10000):
    w=np.ones((reps,len(pert)));rng=np.random.default_rng(20261215)
    for level in [pert] if context is None else [pert,context]:
        u,t=np.unique(level,return_inverse=True);N=len(u)
        w*=rng.multinomial(N,np.ones(N)/N,size=reps)[:,t]
    assert np.all(w.sum(1)>0)
    return w/w.sum(1,keepdims=True)

def ece(p,y):
    ix=p.argsort(kind='stable');p=p[ix]
    ps=np.r_[0.,np.cumsum(p,dtype='float64')]
    ys=np.r_[0.,np.cumsum(y[ix],dtype='float64')]
    cut=np.arange(16)*(p.size//15)+np.minimum(np.arange(16),p.size%15)
    edges=p[np.minimum(p.size-1,cut)]
    l=p.searchsorted(edges);h=p.searchsorted(edges,'right')
    iy=ys[l]+(ys[h]-ys[l])*(cut-l)/(h-l)
    return np.abs(np.diff(ps[cut]-iy)).sum()/len(p)
def ap(p,y):
    if not y.any() or y.all():return 0.
    ix=np.argsort(-p,kind='stable')
    end=np.r_[np.flatnonzero(np.diff(p[ix])),len(p)-1]
    cum=np.cumsum(y[ix])[end]
    return (cum/(end+1)*np.diff(cum,prepend=0)).sum()/cum[-1]
def holm(p):
    ix=np.argsort(p);n=len(ix);a=np.zeros(n)
    a[ix]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[ix]*np.arange(n,0,-1)))
    return a

