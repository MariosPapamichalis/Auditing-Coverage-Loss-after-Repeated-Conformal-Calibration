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
    relevant=g[pg[gkeep]>pcut]
    relevant_r=r[(a>0)&(pr[r-k]>pcut)]
    blocks=[(int(i),int(min(i+arg.block-1,relevant[-1]))) for i in range(relevant[0],relevant[-1]+1,arg.block)]
    gs=np.ascontiguousarray(blocks,np.int32);rs=np.asarray(relevant_r,np.int32)
    lib=ctypes.CDLL(str(HERE/'kernel.so')).eval
    ary=ndpointer(dtype=np.int32,flags='C_CONTIGUOUS'); flt=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    lib.argtypes=[ctypes.c_int]*5+[ary,ctypes.c_int,ary,ary,ary,flt,flt,ctypes.c_int];lib.restype=None
    tick=time.monotonic()
    for j in range(J):
        order=rank[priv,j].argsort(); accum=np.zeros((len(blocks),len(rs),2))
        for h in range(J):
            yh=oi[:,h]; x=rank[priv[order],h]
            pts=sorted({val for lo,hi in blocks for val in (lo-1,hi-1,lo,hi)})
            cache={i:np.searchsorted(np.sort(x[:i]),yh).astype(np.int32) for i in pts}
            pre=np.ascontiguousarray([[cache[lo-1],cache[hi-1],cache[lo],cache[hi]] for lo,hi in blocks],np.int32)
            allx=np.searchsorted(np.sort(x),yh).astype(np.int32)
            tmp=np.zeros_like(accum)
            lib(M,N,T,arg.stride,len(blocks),gs,len(rs),rs,pre,allx,sf,tmp,arg.threads)
            accum+=tmp/J
        for z,(lo,hi) in enumerate(blocks):
            sl=slice(lo-g[0],hi-g[0]+1);sr=slice(rs[0]-r[0],rs[-1]-r[0]+1)
            low[j,sl,sr]=accum[z,:,0];high[j,sl,sr]=accum[z,:,1]
        print(d,'score',j,'elapsed',round(time.monotonic()-tick,1),flush=True)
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
    vals['grid']={'g_block':arg.block,'outcome_stride':arg.stride,'tail_cut':arg.cut}
    print(vals,flush=True);arg.output.write_text(json.dumps(vals,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['cifar','imagenet']);p.add_argument('--base',type=Path,default=Path('/tmp/residualbase'));p.add_argument('--cut',type=float,default=5.e-8);p.add_argument('--block',type=int,required=True);p.add_argument('--stride',type=int,required=True);p.add_argument('--threads',type=int,default=3);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
