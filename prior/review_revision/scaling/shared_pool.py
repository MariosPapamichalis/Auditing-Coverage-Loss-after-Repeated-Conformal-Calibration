"""Exact one-score search on ordered i.i.d. pools. Run with Python, NumPy and SciPy."""
from itertools import combinations, product
from pathlib import Path
import csv
import json
import math
import numpy as np
from scipy.special import betaln, betainc, betaincinv
from scipy.stats import betabinom, norm
from scipy.integrate import quad

HERE = Path(__file__).resolve().parent


def lower_tail_test(mass, level):
    before = np.cumsum(mass) - mass
    return np.divide(np.clip(level-before, 0, mass), mass,
                     out=np.zeros_like(mass), where=mass > 0)


def min_mass(mass, budget):
    if budget == 0:
        return np.zeros_like(mass)
    survival = np.cumsum(mass[::-1])[::-1]
    survival = np.minimum(survival, 1.0)
    # Stable difference between adjacent survival probabilities to a power.
    ratio = np.divide(mass, survival, out=np.zeros_like(mass), where=survival > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return survival**budget * (-np.expm1(budget*np.log1p(-np.clip(ratio,0,1))))


def analyse(N, n, B, alpha=.05, tau=.25, p=.90):
    k = (9*(n+1)+9)//10 if p==.90 else math.ceil(p*(n+1))
    assert 1 <= k <= n <= N
    ranks = np.arange(k,N-n+k+1,dtype=float)
    if N == n:
        prob = np.ones(1)
    else:
        logp = betabinom.logpmf(ranks-k,N-n,k,n+1-k)
        prob = np.exp(logp-max(logp))
        prob /= prob.sum()
    m = prob @ ranks
    assert np.isclose(m,k*(N+1)/(n+1))
    std = math.sqrt(k*(n+1-k)*(N-n)/((n+1)**2*(n+2)*(N+1)))
    honest = m/(N+1)
    ell = (1-tau)**(B-1)
    s = 1-(1-tau)**B
    b = s/tau
    g = lower_tail_test(prob,tau)
    low = lower_tail_test(prob,alpha)
    c = betaincinv(k,n+1-k,alpha)
    fresh_flags = betainc(ranks,N+1-ranks,c)
    # Conditional mean first-minus-release given R=r,C=c is proportional to 1-c.
    fresh_flags_harm = betainc(ranks,N+2-ranks,c)
    assert abs(prob @ g - tau)<1e-11
    assert abs(prob @ low-alpha)<1e-11
    assert abs(prob @ fresh_flags-alpha)<1e-10
    best = min_mass(prob,B)
    later = min_mass(prob,B-1)
    surv = np.cumsum(prob[::-1])[::-1]
    sumrank = np.cumsum((ranks*prob)[::-1])[::-1]
    h_best = later*(sumrank-ranks*surv)/(N+1)
    mean_fail = np.dot(prob*(1-g),ranks)/(1-tau)
    q_gate = prob*(ell+(b-ell)*g)
    h_gate = (s-tau)/tau*prob*g*(mean_fail-ranks)/(N+1)
    out = dict(N=N,n=n,k=k,B=B,alpha=alpha,tau=tau,sd_rank_pp=100*std)
    for name,q,h in [('best',best,h_best),('gate',q_gate,h_gate)]:
        loss = honest-q@ranks/(N+1)
        assert abs(np.sum(q)-1)<1e-10 and abs(loss-np.sum(h))<1e-10
        fresh_power = q @ fresh_flags
        rank_power = q @ low
        out.update({name+'_loss_pp':100*loss, name+'_fresh_power_pct':100*fresh_power,
                    name+'_rank_power_pct':100*rank_power,
                    name+'_fresh_pass_loss_pp':100*(h@(1-fresh_flags_harm))/(1-fresh_power),
                    name+'_rank_pass_loss_pp':100*(h@(1-low))/(1-rank_power)})
    return out


def exhaustive_fixture():
    # Enumerate actual calibration subsets and all pairs on an ordered pool; the
    # expected order-statistic coverage at pool rank r is r/(N+1).
    N,n,k,B,alpha,tau=7,4,3,2,.1,.25
    subsets=list(combinations(range(1,N+1),n))
    draws=np.array([sub[k-1] for sub in subsets])
    prob=np.bincount(draws,minlength=N+1)/len(draws)
    g=lower_tail_test(prob,tau)
    honest=draws.mean()/(N+1)
    covbest,covgate=0.,0.
    for r,t in product(draws, repeat=2):
        covbest+=min(r,t)/(N+1)/len(draws)**2
        psecond=(1-g[r])*g[t]
        covgate+=((1-psecond)*r+psecond*t)/(N+1)/len(draws)**2
    exact=analyse(N,n,B,alpha,tau,p=.60)
    expected=np.array([100*(honest-covbest),100*(honest-covgate)])
    assert np.allclose(expected,[exact['best_loss_pp'],exact['gate_loss_pp']],atol=1e-10,rtol=0)
    return dict(subsets=len(subsets),ordered_lists=len(subsets)**2,best_pp=expected[0],gate_pp=expected[1])


def asymptotics(B=20,tau=.25,alpha=.05,rho=400/700):
    ell=(1-tau)**(B-1)
    s=1-(1-tau)**B
    b=s/tau
    c=math.sqrt(1-rho)
    za,zt=norm.ppf([alpha,tau])
    joint=quad(lambda x:norm.pdf(x)*norm.cdf((zt-c*x)/math.sqrt(rho)), -np.inf,za)[0]
    mu=quad(lambda x:x*B*norm.pdf(x)*norm.cdf(x)**(B-1),-np.inf,np.inf)[0]
    return dict(best_constant=mu,gate_constant=(s-tau)*norm.pdf(zt)/(tau*(1-tau)),
                fresh_asym_power_pct=100*(ell*alpha+(b-ell)*joint),
                rank_asym_power_pct=100*(ell*alpha+(b-ell)*min(alpha,tau)))


if __name__=='__main__':
    rows=[]
    # Vary budgets, absolute sample size, sample fraction and allowed honest alarms.
    for N,n in [(350,200),(700,200),(700,400),(700,600),(1400,400),(1400,800),(700,700)]:
        for B,alpha in product([1,5,20,50],[.01,.05,.10]):
            rows.append(analyse(N,n,B,alpha))
    with (HERE/'sweep.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    B,tau,alpha=20,.25,.05
    ell=(1-tau)**(B-1)
    b=(1-(1-tau)**B)/tau
    integral=(1-(1-alpha)**4)/4
    result=dict(primary=analyse(700,400,20),asymptotic=asymptotics(),
                three_replay_ceiling_pct=100*(ell*alpha+(b-ell)*integral),
                exhaustive_fixture=exhaustive_fixture())
    (HERE/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
