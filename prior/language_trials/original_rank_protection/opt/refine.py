import argparse, ctypes, json, time
from pathlib import Path
import numpy as np
from scipy.stats import betabinom,hypergeom
from scipy.optimize import brentq
from numpy.ctypeslib import ndpointer

HERE=Path(__file__).resolve().parent
def quant_dist(m):
    x=np.arange(361,m-39+1)
    p=betabinom.pmf(x-361,m-400,361,40)
    assert abs(p.sum()-1)<2.e-8
    return x,p/p.sum()

def optimize(P,Q,A,delta,alpha=.05,keep=False):
    P=P.ravel();Q=Q.ravel();A=A.ravel()
    def alarm(z):
        value=A-z*Q
        ok=(P>1e-290)&(value>0)
        ids=np.flatnonzero(ok); idx=ids[np.argsort(-(value[ids]/P[ids]),kind='stable')]
        end=np.searchsorted(np.cumsum(P[idx]),alpha)
        selected=idx[:end]; rest=alpha-P[selected].sum()
        partial=idx[end] if end<len(idx) else None
        frac=np.clip(rest/P[partial],0,1) if partial is not None else 0.
        a=A[selected].sum(); q=Q[selected].sum()
        if partial is not None:a+=frac*A[partial];q+=frac*Q[partial]
        return (delta-a)/(1-q),q,end
    z=delta
    for _ in range(24):
        zz,q,end=alarm(z)
        if abs(zz-z)<1e-13:break
        z=zz
    return float(zz),float(q)

def run(arg):
    root=arg.base
    d=arg.dataset
    data=np.load(root/'hidden'/'data'/f'{d}_lookup.npz')
    sc=data['true_scores']; J=sc.shape[1]
    parts=np.split(np.random.default_rng(77115+(d=='imagenet')).permutation(len(sc)),np.rint(len(sc)*np.cumsum([.06,.17,.24,.13,.18])).astype(int))
    priv,out=parts[2],parts[5]; M,N,k,T=len(priv),700,361,len(out)
    ids=np.arange(len(sc)); rank=np.stack([np.lexsort((ids,sc[:,j])).argsort() for j in range(J)],axis=1)
    pi=np.sort(rank[priv],axis=0); oi=np.sort(rank[out],axis=0)
    fullg,pg=quant_dist(M); fr,pr=quant_dist(N)
    gkeep=pg>1.e-18; rkeep=pr>1.e-18
    g,r=fullg[gkeep],fr[rkeep]
    imax=np.searchsorted(np.cumsum(pr),.25)
    gate=np.zeros(len(pr));gate[:imax]=1.;gate[imax]=(.25-pr[:imax].sum())/pr[imax]
    sf=np.zeros(N+1);sf[:k]=1;fail=pr*(1-gate)/.75;sf[k:k+len(pr)]=np.maximum(0,1-np.cumsum(fail))
    l0=.75**19;l1=(1-.75**20)/.25;v=.75*(1-.75**19)/.25
    # Distribution of the released pivot under honest execution, pooled only after varying its score.
    mass=np.array([betabinom.pmf(g-x,M-N,x,N-x+1)*pr[x-k] for x in r]).T
    assert abs(mass.sum()-1)<1e-9
    score_losses=np.array([np.searchsorted(oi[:,j],pi[g-1,j],'right')/T for j in range(J)])
    a=gate[r-k]
    lr=l0+(l1-l0)*a
    P=np.broadcast_to(mass[None]/J,(J,len(g),len(r)))
    Q=P*lr
    C=score_losses[:,:,None]
    delta=float(((P-Q)*C).sum())
    P=P.copy()
    # Certified K intervals default to [0,1] in tails.
    low=np.zeros_like(P);high=np.ones_like(P)
    # Bracket only the g, r with non-negligible influence; keep others in [0,1].
    pcut=arg.cut
    lib=ctypes.CDLL(str(HERE/'fast.so')).eval_mask
    ary=ndpointer(dtype=np.int32,flags='C_CONTIGUOUS'); flt=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    byte=ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')
    lib.argtypes=[ctypes.c_int]*5+[ary,ctypes.c_int,ary,ary,ary,flt,flt,ctypes.c_int,byte];lib.restype=None
    def stage(block,stride,pcut,mask):
        relevant=g[pg[gkeep]>pcut]; rs=np.asarray(r[(a>0)&(pr[r-k]>pcut)],np.int32)
        blocks=[(int(i),int(min(i+block-1,relevant[-1]))) for i in range(relevant[0],relevant[-1]+1,block)]
        sr=slice(rs[0]-r[0],rs[-1]-r[0]+1)
        tick=time.monotonic()
        for j in range(J):
            order=rank[priv,j].argsort()
            valid=[(u,w) for u,w in blocks if np.any(mask[j,u-g[0]:w-g[0]+1,sr])]
            for pos in range(0,len(valid),25):
                bb=valid[pos:pos+25]; gs=np.ascontiguousarray(bb,np.int32)
                active=np.ascontiguousarray([mask[j,u-g[0]:w-g[0]+1,sr].any(axis=0) for u,w in bb],np.uint8)
                accum=np.zeros((len(bb),len(rs),2))
                pts=sorted({value for lo,hi in bb for value in (lo-1,hi-1,lo,hi)})
                for h in range(J):
                    yh=oi[:,h]; x=rank[priv[order],h]
                    cache={i:np.searchsorted(np.sort(x[:i]),yh).astype(np.int32) for i in pts}
                    pre=np.ascontiguousarray([[cache[lo-1],cache[hi-1],cache[lo],cache[hi]] for lo,hi in bb],np.int32)
                    allx=np.searchsorted(np.sort(x),yh).astype(np.int32)
                    tmp=np.zeros_like(accum)
                    lib(M,N,T,stride,len(bb),gs,len(rs),rs,pre,allx,sf,tmp,arg.threads,active)
                    accum+=tmp/J
                for z,(lo,hi) in enumerate(bb):
                    sl=slice(lo-g[0],hi-g[0]+1); key=active[z].astype(bool)
                    for i,bounds,fn in [(0,low,np.maximum),(1,high,np.minimum)]:
                        old=bounds[j,sl,sr]
                        old[:,key]=fn(old[:,key],accum[z,key,i])
            print(d,'block',block,'score',j,'elapsed',round(time.monotonic()-tick,1),flush=True)
    def shortlist():
        lower=P*v*a*(low-C); upper=P*v*a*(high-C)
        def select(pp,qq,lower,upper):
            zmin,_=optimize(pp,qq,upper,delta);zmax,_=optimize(pp,qq,lower,delta)
            positive=pp>1.e-100
            candidate=np.zeros_like(pp,dtype=bool)
            p=pp[positive];s=(lower[positive]-zmax*qq[positive])/p
            ix=np.argsort(-s);cut=max(0.,s[ix[np.searchsorted(np.cumsum(p[ix]),.05)]])
            candidate[positive]=(upper[positive]-zmin*qq[positive])/p >= cut-1e-7
            return candidate
        t=select(P,Q,lower,upper)
        f=select(*[z.sum(axis=2) for z in (P,Q,lower,upper)])
        return (t|f[:,:,None]) & (P>2e-14) & (a>0)
    stage(arg.block,arg.stride,arg.cut,np.ones_like(P,dtype=bool))
    active=shortlist()
    print('active',int(active.sum()),flush=True)
    if arg.finish:
        stage(1,1,1e-12,active)
    print('maximum width',np.max(high-low),flush=True)
    signed_lo=P*v*a*(low-C); signed_hi=P*v*a*(high-C)
    assert np.all(signed_lo<=signed_hi+1e-14)
    vals={}
    for interface,axis in [('rank',False),('fresh',True)]:
        arrays=[X.sum(axis=2) if axis else X for X in [P,Q,signed_lo,signed_hi]]
        # Bound loss removed, keeping exact total paired loss in the numerator.
        lo,pow1=optimize(arrays[0],arrays[1],arrays[3],delta)
        hi,pow2=optimize(arrays[0],arrays[1],arrays[2],delta)
        vals[interface]=[100*lo-1e-6,100*hi+1e-6]
    vals['gain']=[vals['fresh'][0]-vals['rank'][1],vals['fresh'][1]-vals['rank'][0]]
    vals['unfiltered_pp']=100*delta
    vals['honest_mass_sum']=float(P.sum());vals['searched_mass_sum']=float(Q.sum())
    vals['mean_loss_bracket_pp']=[float(signed_lo.sum()*100),float(signed_hi.sum()*100)]
    assert vals['mean_loss_bracket_pp'][0]-1e-5<=100*delta<=vals['mean_loss_bracket_pp'][1]+1e-5
    vals['grid']={'g_block':arg.block,'outcome_stride':arg.stride,'tail_cut':arg.cut,'exact_refinement':arg.finish}
    print(vals,flush=True);arg.output.write_text(json.dumps(vals,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['cifar','imagenet']);p.add_argument('--base',type=Path,default=Path('/tmp/residualbase'));p.add_argument('--cut',type=float,default=5.e-8);p.add_argument('--finish',action='store_true');p.add_argument('--block',type=int,required=True);p.add_argument('--stride',type=int,required=True);p.add_argument('--threads',type=int,default=3);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
