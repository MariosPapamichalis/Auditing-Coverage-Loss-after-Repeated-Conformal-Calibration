"""Cross-check Gaussian results and elementary enumerations."""
from pathlib import Path
from itertools import product
import json
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from retry_cap import rank_policy, grid, train_finite, limited_upper, train_infinite

def main():
    x=np.array([-2.,-1.,.5,2.]); p=np.array([.1,.25,.4,.25]); a=np.array([.16,.7,.95,1.])
    for B in (2,3,5):
        J=rank_policy(x,p,a,B)
        raw=0
        for it in product(range(4),repeat=B):
            i=np.asarray(it)
            raw+=p[i].prod()*np.max(a[i]*(x[i[0]]-x[i]))
        assert abs(np.sum(J*(x[:,None]-x)*a)-raw)<1e-12
    for alpha in [.01,.05,.1]:
        x,p,e,f,lo,_=train_finite(70,2,alpha,steps=50)
        hi=limited_upper(x,p,e,f,2,alpha,sub=30)
        # At B=2 the second candidate's expected positive loss declines
        # strictly in its coordinate; threshold audit is exactly optimal.
        q=norm.ppf(alpha)
        exact=quad(lambda t:norm.pdf(t)*(norm.pdf(t)-t*norm.sf(t)),q,15)[0]
        assert lo<exact<hi
        small=train_infinite(160,alpha)[:2]
        rec=json.loads((Path(__file__).parent/f'res_Binf_a{alpha}.json').read_text())
        assert max(small[0],rec['lower'])<min(small[1],rec['upper'])
        print(f"alpha={alpha}: enumeration OK; B=2 exact {exact:.8f} in [{lo:.6f},{hi:.6f}]; independent K=160 unlimited enclosure {small}.")
if __name__=='__main__':main()
