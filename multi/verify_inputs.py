"""Verify score-grid risk estimates and exact selection-valid honest lower bound."""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.special import betainc
from scipy.integrate import quad
from fetch import CIFAR,IMAGE
here=Path(__file__).resolve().parent
def validate():
    alpha=quad(lambda u:max(0.,1-5*betainc(91,6,u)),0,1,epsabs=1e-13)[0]
    assert .90107<alpha<.90109
    for tag in CIFAR+IMAGE:
        P=np.load(here/'games'/(tag+'.npz')); Q=np.load(here/'devgames'/(tag+'.npz'))
        assert len(P['scores'])==(6500 if tag in CIFAR else 32500)
        assert len(Q['scores'])==(2500 if tag in CIFAR else 12500)
        assert np.array_equal(P['feature_risk'],Q['risk'])
        assert np.array_equal(P['cost'],Q['cost'])
        for D in [P,Q]:
            for j in range(5):
                pos=D['scores'][:,j]-256*j
                assert pos.min()>=0 and pos.max()<256
                r=1-np.cumsum(np.bincount(pos,minlength=256))/len(pos)
                assert np.array_equal(r,D['risk'][256*j:256*(j+1)])
                assert np.all(np.diff(D['cost'][256*j:256*(j+1)])>=0)
                assert D['cost'][(j+1)*256-1] == (100 if tag in CIFAR else 1000)
    print('all five rosters, grids and marginal risks verified; honest coverage bound',alpha)
if __name__=='__main__':validate()
