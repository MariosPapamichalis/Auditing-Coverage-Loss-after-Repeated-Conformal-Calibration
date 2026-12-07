"""Exact saddle-point check for a two-attempt audit game. Requires only Python."""
from fractions import Fraction as F
from itertools import combinations


def vertices(inequalities):
    """Vertices of the two-dimensional polygon Ax <= c by intersecting constraint lines."""
    result = set()
    for (a, b, c), (d, e, f) in combinations(inequalities, 2):
        det = a * e - b * d
        if det:
            x, y = F(c * e - b * f, det), F(a * f - c * d, det)
            if all(u*x+v*y <= z for u, v, z in inequalities):
                result.add((x, y))
    return sorted(result)


def risk(audit, analyst):
    a, b = audit
    x, y = analyst
    low_mass = F(1,2) + x - y
    return 10 * (b*x - a*y) / (b*low_mass + a*(1-low_mass))


# Coordinates x,y are unconditional probabilities of switching within the two mixed lists.
analysts = vertices([(-1,0,0),(0,-1,0),(1,0,F(1,4)),(0,1,F(1,4)),(1,-1,F(1,10))])
# Coordinates a,b are pass probabilities for honest artifacts A,B.
auditors = vertices([(-1,0,0),(0,-1,0),(1,0,1),(0,1,1),(-1,-1,F(-19,10))])
assert len(analysts) == 5 and len(auditors) == 3
best_audit = (F(1), F(9,10))
best_answer = (F(1,10), F(0))
value = risk(best_audit, best_answer)
# Cross sections of the ratio with a positive affine denominator attain extrema at vertices.
assert min(risk(a, best_answer) for a in auditors) == value
assert max(risk(best_audit, s) for s in analysts) == value == F(45,47)
assert max(risk((1,1), s) for s in analysts) == 1
assert max(risk(best_audit, s) for s in [(F(0),F(0)),(F(1,4),F(0)),(F(0),F(1,4)),(F(1,4),F(1,4))]) > value
# A direct four-list check of both endpoints of the saddle.
lists = [(0,0),(0,1),(1,0),(1,1)]
C = (90,80)
W = (1,2)
events = []
for first, second in lists:
    switch = F(2,5) if (first, second) == (0,1) else F(0)
    for index, p in [(first,(1-switch)/4),(second,switch/4)]:
        events.append((best_audit[index],p,C[first]-C[index],W[index]))
assert sum(p*w for _,p,_,w in events) == F(8,5)
assert sum(a*p*d for a,p,d,_ in events)/sum(a*p for a,p,_,_ in events) == value
print("Width cap: 8/5. No audit: 1 point. Optimal size-5% audit: 45/47 points.")
