"""Check the compiled per-pool oracle values and mixed witnesses on finite slates."""
import numpy as np
from study import Study
s = Study(2)
rng = np.random.default_rng(3412)
for B in (1, 3, 20):
    M = 64
    r, w, a, b = (np.ascontiguousarray(rng.integers(0,12,size=(M,B))/20.) for _ in range(4))
    actual = np.zeros((M,2))
    atom = np.zeros((M,B))
    s.lib.outcomes(M,B,2,r,w,a,b,actual)
    s.lib.witness(M,B,2,.03,.20,r,w,a,atom)
    want = np.zeros_like(actual)
    mix = np.zeros_like(atom)
    for j in range(M):
        for f in range(B):
            d = r[j] - r[j,f]
            eligible = w[j]<=w[j,f]
            for i,q in enumerate([a,b]):
                want[j,i] += np.max(((1-q[j])*d)[eligible])/B
            ok = eligible & (d>=0) & (d<=.20)
            weights = np.exp((1-a[j,ok])*d[ok]/.03)
            mix[j,ok] += weights/weights.sum()*d[ok]/B
    np.testing.assert_allclose(actual,want,atol=1e-13)
    np.testing.assert_allclose(atom,mix,atol=1e-13)
print("Python enumeration agrees for all 192 slates.")
