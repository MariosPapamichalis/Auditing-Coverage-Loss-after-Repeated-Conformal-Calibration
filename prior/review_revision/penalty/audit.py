"""Frozen committed probability of flagging a candidate."""
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def flags(phi, candidate_ids, ranks, coverage, nrows):
    x=np.clip((coverage-80)*3,0,50.9999)
    y=np.clip((ranks.astype(float)-592)*.5,0,38.9999)
    base=x.astype(int)*40+y.astype(int)+(candidate_ids.astype(int)//nrows)*2080
    x=x%1
    y=y%1
    return (1-y)*((1-x)*phi[base]+x*phi[base+40])+y*((1-x)*phi[base+1]+x*phi[base+41])


def parameters(directory, name):
    with np.load(directory/'audit.npz') as file:
        return file['phi'],float(file['pivot']),float(file['imagenet_threshold']) if name=='imagenet' else 0.
