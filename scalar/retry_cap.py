"""Scalar retry game under Gaussian observations. Deterministic primal and dual bounds."""
from pathlib import Path
import itertools, json, argparse
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.integrate import quad
from scipy.optimize import linprog, minimize_scalar
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.stats import norm


def grid(K,L=5.2):
    edges=np.linspace(-L,L,K+1)
    edges[[0,-1]]=[-np.inf,np.inf]
    # Complementary normal CDF prevents cancellation in the right tail.
    lo,hi=edges[:-1],edges[1:]
    p=np.where(lo>=0,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))
    x=(norm.pdf(lo)-norm.pdf(hi))/p
    return edges,p,x

def rank_policy(x,p,passprob,B,idx=None):
    if idx is None: idx=np.arange(len(x))
    delta=x[idx,None]-x
    payoff=passprob*delta
    order=np.argsort(-payoff,axis=1,kind='stable')
    weight=p[order]
    if B=='inf':
        win=np.zeros_like(weight);win[:,0]=1.
    else:
        surv=(1.-weight.cumsum(axis=1)).clip(0,1)**(B-1)
        win=-np.diff(surv,axis=1,prepend=1.)
    win*=np.take_along_axis(payoff,order,axis=1)>0
    joint=np.zeros_like(win)
    np.put_along_axis(joint,order,win*p[idx,None],axis=1)
    return joint

def eval_lower(x,p,edges,joint,alpha,lam):
    # The candidate-bin strategy observes only the bins. Every later draw
    # conditioned on its bin then has the original within-bin distribution.
    slope=joint.sum(axis=0)/p
    intercept=(x@joint)/p
    z=np.divide(intercept-lam,slope,out=np.zeros_like(slope),where=slope>0)
    t=np.clip(z,edges[:-1],edges[1:])
    excess=np.where(slope>0,(intercept-lam)*(ndtr(t)-ndtr(edges[:-1]))
                    -slope*(norm.pdf(edges[:-1])-norm.pdf(t)),0)
    return np.sum((intercept-slope*x)*p)-alpha*lam-excess.sum()

def train_finite(K,B,alpha,steps=135,L=5.2):
    edges,p,x=grid(K,L)
    clusters=np.minimum((np.cumsum(p)*6).astype(int),5)
    groups=[np.flatnonzero(clusters==g) for g in range(6)]
    G=len(groups); flags=np.zeros(K); pri=np.inf
    planes=[];rhs=[];joint_hist=[];best=None
    for z in range(steps):
        joint=rank_policy(x,p,1-flags,B)
        grads=np.stack([(joint[part]*(x[part,None]-x)).sum(axis=0) for part in groups])
        val=grads.sum(axis=0)@(1-flags)
        if val<pri:pri=val;best=1.-flags.copy()
        # Each group receives a separate lower envelope and a separate adversary mix.
        planes.append(np.column_stack([-grads,-np.eye(G)]));rhs.extend(-grads.sum(1))
        joint_hist.append(joint)
        A=np.vstack([np.r_[p,np.zeros(G)],*planes])
        res=linprog(np.r_[np.zeros(K),np.ones(G)],A_ub=A,b_ub=np.r_[alpha,rhs],
                   bounds=[(0,1)]*K+[(0,None)]*G,method='highs')
        assert res.success
        flags=res.x[:K].clip(0,1); flags*=min(1.,(alpha-1e-12)/max(1e-15,p@flags))
        if pri-res.fun<.0002:break
    dm=(-res.ineqlin.marginals[1:]).clip(0).reshape(-1,G)
    mix=np.zeros_like(joint)
    for gi,part in enumerate(groups):
        ws=dm[:,gi]; ws=ws/ws.sum() if ws.sum()>0 else np.ones(len(ws))/len(ws)
        for w,J in zip(ws,joint_hist):
            if w>0:mix[part]+=w*J[part]
    ans=minimize_scalar(lambda lam:-eval_lower(x,p,edges,mix,alpha,lam),bounds=(0,100),method='bounded')
    lower=-ans.fun-2e-8
    return x,p,edges,1-best,lower,z+1

def limited_upper(x,p,edges,flags,B,alpha,sub=10,L=5.2):
    # Refine the WITHIN-CELL response to a feasible constant audit. Explicit
    # midpoint rounding costs at most one fine-cell diameter + Gaussian tails.
    K=len(x); h=2*L/K/sub; fine=L*2/sub/K
    e,fp,fx=grid(K*sub,L)
    fx=np.linspace(-L+h/2,L-h/2,K*sub)
    a=1.-np.repeat(flags,sub)
    assert fp@(1-a)<=alpha+2e-11
    ans=0
    for start in range(0,len(fx),90):
        ix=np.arange(start,min(start+90,len(fx)))
        J=rank_policy(fx,fp,a,B,ix)
        ans+=np.sum(J*(fx[ix,None]-fx)*a)
    tail=2*(norm.pdf(L)-L*norm.sf(L))
    return ans+h+(B+1)*tail+2e-8

def train_infinite(K,alpha,L=5.2):
    edges,p,x=grid(K,L)
    groups=np.arange(K); a=np.ones(K)
    ps=list(zip(*np.tril_indices(K,k=-1)))
    # Simultaneously add the most violated constraint of each first cell.
    for it in range(1):
        i,j=np.array(ps).T
        rows=np.repeat(np.arange(len(ps)),2)
        cols=np.column_stack([j,K+i]).ravel()
        vals=np.column_stack([x[i]-x[j],-np.ones(len(i))]).ravel()
        A=coo_matrix((vals,(rows,cols)),shape=(len(i),2*K)).tocsr()
        A=vstack([csr_matrix(np.r_[-p,np.zeros(K)]),A])
        res=linprog(np.r_[np.zeros(K),p],A_ub=A,b_ub=np.r_[alpha-1.,np.zeros(len(i))],
                    bounds=[(0,1)]*K+[(0,None)]*K,method='highs')
        assert res.success,res.message
        a=res.x[:K].clip(0,1)
        pay=a*(x[:,None]-x)
        m=pay.argmax(axis=1)
        add=[]
        if not add:break
        ps.extend(add)
    joint=np.zeros((K,K))
    dm=(-res.ineqlin.marginals[1:]).clip(0)
    for w,(i,j) in zip(dm,ps):joint[i,j]+=w
    # Each first-rank conditional distribution must have mass <= 1. Unused
    # probability is allocated to fallback, whose payoff is exactly zero.
    den=joint.sum(axis=1)
    joint*=np.minimum(1.,p/np.maximum(den,1e-100))[:,None]
    opt=minimize_scalar(lambda lam:-eval_lower(x,p,edges,joint,alpha,lam),bounds=(0,100),method='bounded')
    lower=-opt.fun-3e-8
    # Interpolate the optimized audit on the interior. The whole left
    # tail is flagged; the CDF and normal first moment give exact honest size.
    xp=np.r_[-L,x[1:-1],L]
    ap=a.copy(); ap[0]=0
    mu=norm.pdf(xp[:-1])-norm.pdf(xp[1:])
    prob=ndtr(xp[1:])-ndtr(xp[:-1]);gap=np.diff(xp)
    rightwt=(mu-xp[:-1]*prob)/gap
    nodemass=np.zeros(len(xp));nodemass[:-1]+=prob-rightwt;nodemass[1:]+=rightwt
    nodemass[0]+=ndtr(-L);nodemass[-1]+=ndtr(-L)
    # Left-tail pass zero constrains the first node. Spend residual budget
    # proportionally across all other nodes.
    budget=nodemass@(1-ap)
    if budget>alpha-1e-10:
        scale=(alpha-1e-10-nodemass[0])/(budget-nodemass[0])
        ap[1:]=1-(1-ap[1:])*scale
    assert nodemass@(1-ap)<=alpha+1e-11
    # For every small interval upper bound by the larger endpoint pass
    # and the loss at the smaller endpoint. Account for the right tail.
    u=np.unique(np.r_[xp,np.linspace(-L,L,20001)])
    au=np.interp(u,xp,ap)
    slopes=np.r_[np.maximum(au[1:],au[:-1]),au[-1]]
    lines=[(0.,0.)]+list(zip(slopes,-u*slopes))
    # Integrate the exact upper envelope of the lines and fallback zero. Integrate the piecewise-affine envelope.
    hull=[];starts=[]
    for m,b in sorted(lines):
        if hull and m==hull[-1][0]:
            hull.pop();starts.pop()
        z=(hull[-1][1]-b)/(m-hull[-1][0]) if hull else -np.inf
        while hull and z<=starts[-1]:
            hull.pop();starts.pop()
            z=(hull[-1][1]-b)/(m-hull[-1][0]) if hull else -np.inf
        hull.append((m,b));starts.append(z)
    upper=0
    for lo,hi,(m,b) in zip(starts,[*starts[1:],np.inf],hull):
        upper+=m*(norm.pdf(lo)-norm.pdf(hi))+b*(ndtr(hi)-ndtr(lo))
    return lower,upper+3e-8,it+1

def solve(B,alpha,K=100):
    if B=='inf':
        lo,hi,it=train_infinite(320,alpha)
        return dict(B='infinity',alpha=alpha,lower=lo,upper=hi,steps=it)
    x,p,e,flags,lo,it=train_finite(K,B,alpha)
    hi=limited_upper(x,p,e,flags,B,alpha)
    mu=quad(lambda t:t*B*norm.pdf(t)*ndtr(t)**(B-1),-15,15,epsabs=3e-12)[0]
    return dict(B=B,alpha=alpha,lower=lo,upper=hi,steps=it,unaudited=mu)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--B',default='5');ap.add_argument('--alpha',type=float,default=.05);ap.add_argument('--K',type=int,default=100)
    args=ap.parse_args()
    out=solve('inf' if args.B=='inf' else int(args.B),args.alpha,args.K)
    print(json.dumps(out),flush=True)
    (Path(__file__).parent/f'res_B{args.B}_a{args.alpha}.json').write_text(json.dumps(out,indent=2)+'\n')
