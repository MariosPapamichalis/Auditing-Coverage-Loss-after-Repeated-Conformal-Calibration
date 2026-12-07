"""Group the unknown comparator pass probability by its fixed rank before applying its band."""
import json
import math
import numpy as np
from sim import Simulator
from witness import OUT,predict
from witness_certify import R0,sha
N=12000000
SEED=3408111
ERR=.005
BASES=['w','w2','x','x2','xw','x2w','x2w2']
def varbound(a,b,sums): # empirical second central moment upper via E[y^2]
    return np.maximum(a,b).sum()/(sums['n'].sum()-1)
def bounds():
    sim=Simulator(); fit=np.load(OUT/'scoring.npz'); th=json.loads((OUT/'threshold.json').read_text())
    assert th['witness_sha256']==sha(OUT/'scoring.npz')==json.loads((OUT/'freeze.json').read_text())['sha256']
    f=np.load(OUT.parent/'baseline_outputs'/'rank_flags.npz')
    pblo=1-f['finite_upper']; pbhi=1-f['finite_lower'];pb=1-f['finite_point']
    sums={k:np.zeros(701) for k in BASES+['n']}
    for off in range(0,N,100000):
        ar=sim.draw(min(100000,N-off),SEED,threads=2,offset=off)
        rank=ar[:,3];scores=predict(sim,fit,ar[:,2],rank)
        w=(scores<th['score'])+(1-th['tie_probability'])*(scores==th['score'])
        x=sim.loss(ar)-R0
        sums['n']+=np.bincount(rank,minlength=701)
        for k,y in zip(BASES,[w,w*w,x,x*x,x*w,x*x*w,(x*w)**2]):
            sums[k]+=np.bincount(rank,weights=y,minlength=701)
    np.savez_compressed(OUT/'grouped_moments.npz',**sums)
    result=evaluate(sums,pblo,pbhi,pb)
    (OUT/'grouped_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

def evaluate(z,lo,hi,p):
    n=z['n'].sum()
    # Empirical Bernstein for each fixed true moment, with mean and variance
    # worst-cased over its confidence band after accumulating by observed rank.
    # Three unknown quantities h=p−w, v=xh, and p have linear means and
    # convex second moments. The per-rank worst second moment is at an endpoint.
    def mom(key,t):
        if key=='p':return t*z['n'], t*t*z['n']
        if key=='h':
            return t*z['n']-z['w'],t*t*z['n']-2*t*z['w']+z['w2']
        if key=='v':
            return t*z['x']-z['xw'], t*t*z['x2']-2*t*z['x2w']+z['x2w2']
        if key=='w':return z['w'],z['w2']
        if key=='xw':return z['xw'],z['x2w2']
    ranges={'p':1.,'h':2.,'v':2*(100+abs(R0)),'w':1.,'xw':200.}
    def limits(key):
        ml,ql=mom(key,lo);mu,qu=mom(key,hi)
        vlo=np.minimum(ml,mu).sum()/n
        vhi=np.maximum(ml,mu).sum()/n
        var=varbound(ql,qu,z)
        # Subtract a valid lower bound on n/(n−1) times squared sample mean.
        var=max(0,var-n/(n-1)*max(0.,vlo,-vhi)**2)
        log=math.log(2/(ERR/10));r=math.sqrt(2*var*log/n)+7*ranges[key]*log/(3*(n-1))
        return [vlo-r,vhi+r]
    def div(a,b):
        assert b[0]>0
        vals=np.array(a)[:,None]/b;return [vals.min(),vals.max()]
    def m(key):return mom(key,p)[0].sum()/n
    pos=limits('p');w=limits('w');v=limits('v');h=limits('h');rw=div(limits('xw'),w)
    corr=np.asarray(rw)[:,None]*h
    delta=div([v[0]-corr.max(),v[1]-corr.min()],pos)
    rwpt=m('xw')/m('w')
    benefit=(m('v')-rwpt*m('h'))/m('p')
    return dict(n=int(n),seed=SEED,evaluation_error=ERR,rank_band_error_in_baseline=.0025,
                witness_gain_pp=benefit,witness_gain_CI=delta,witness_passing_loss_pp=rwpt+R0,
                baseline_passing_loss_pp=rwpt+R0+benefit,witness_CI=[R0+x for x in rw],
                witness_detection=1-m('w'),baseline_detection=1-m('p'),v=v,h=h)
if __name__=='__main__':
    bounds()
