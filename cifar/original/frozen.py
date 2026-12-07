"""Prospective minimax certificates for valid five-score selection."""

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.optimize import minimize_scalar

from sampler import Simulator


HERE = Path(__file__).resolve().parent
ROOT = Path('/tmp/audit_freeze_input')
DATASETS = ('cifar100', 'imagenet')
J = 5
B = 20
ALPHA = .05
MWG = .10
TRAIN_POOLS = 85_000
SIZE_POOLS = 200_000
EVAL_POOLS = 320_000
LOWER_POOLS = 700_000
LOWER_BANK = 40
STEPS = 120
SOFT_T = .055
NOISE = .055
TARGET = .0475
LAGRANGE = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15)
NP = 45
NR = 31
COVERAGE_LOW = 82
COVERAGE_STEP = .4
RANK_LOW = 613
RANK_STEP = 2
CONSTANT_RANK = 641
CENTER = np.arange(70., 100.001, .25)
SIZE_ERROR = .001
LOWER_ERROR = .003
METRIC_ERROR = .001
I4 = ndpointer(np.int32, flags='C_CONTIGUOUS')
F8 = ndpointer(np.float64, flags='C_CONTIGUOUS')
BYTE = ndpointer(np.uint8, flags='C_CONTIGUOUS')
I = ctypes.c_int
D = ctypes.c_double


def seed_for(tag):
    return 481112600 + 100*DATASETS.index(tag)


def load_compiled():
    src = HERE/'solver.cpp'
    stem = 'freeze_valid_'+hashlib.sha256(src.read_bytes()).hexdigest()[:18]
    so = Path(tempfile.gettempdir())/(stem+'.so')
    if not so.exists():
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)/'run.so'
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-fopenmp',str(src),'-o',str(tmp)],check=True)
            tmp.replace(so)
    return ctypes.CDLL(str(so))


def audit_oracle():
    f = load_compiled().soft_loss
    f.argtypes = [I,I,I,I4,F8,F8,F8,BYTE,F8,D,F8]
    f.restype = D
    return f


def witness_oracle():
    fn = load_compiled().integrate_witness
    fn.argtypes = [I]*4+[I4]+[F8]*9
    fn.restype = None
    return fn


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True)+'\n')


def radius(variance, n, span, delta):
    z = np.log(2/delta)
    return np.sqrt(2*variance*z/n) + 7*span*z/(3*(n-1))


def interval(sample, span, delta=METRIC_ERROR):
    x = np.asarray(sample)
    est = float(x.mean())
    rad = float(radius(x.var(ddof=1),len(x),span,delta))
    return {'mean':est,'interval':[est-rad,est+rad]}


def ratio(numerator, denominator, span):
    ni = interval(numerator,span)
    di = interval(denominator,1)
    low, high = ni['interval'][0], ni['interval'][1]
    dl, dh = di['interval']; dh = min(1.,dh)
    if dl <= 0:
        bounds = [0.,span]
    else:
        bounds = [max(0.,low/dh),min(span,high/dl)]
    return {'mean':ni['mean']/di['mean'],'interval':bounds,
            'numerator':ni,'denominator':di}


def coordinates(ids, ranks, feature, nrow, record):
    x = np.clip((feature-COVERAGE_LOW)/COVERAGE_STEP,0,NP-1.000001)
    if record=='fresh':
        ranks = np.full_like(ranks,CONSTANT_RANK)
    y = np.clip((ranks-RANK_LOW)/RANK_STEP,0,NR-1.000001)
    ix, iy = x.astype(np.int32), y.astype(np.int32)
    key = (ids//nrow*NP*NR+ix*NR+iy).astype(np.int32)
    return tuple(np.ascontiguousarray(v) for v in (key,x-ix,y-iy))


def flag(table, ids, ranks, feature, nrow, record):
    k,x,y = coordinates(ids,ranks,feature,nrow,record)
    return (1-x)*((1-y)*table[k]+y*table[k+1])+x*((1-y)*table[k+NR]+y*table[k+NR+1])


def project(x, mass, metric):
    v = x.clip(0,1)
    if mass@v <= TARGET:
        return v
    slope = mass/metric
    keep = slope > 0.
    lo, hi = 0., float(np.max(np.maximum(0,x[keep])/slope[keep]))
    for _ in range(46):
        mid = (lo+hi)/2
        if mass@((x-mid*slope).clip(0,1)) > TARGET:
            lo = mid
        else:
            hi = mid
    return (x-hi*slope).clip(0,1)


def fit_table(ids, ranks, features, width, nrows, record):
    c = features[ids]
    losses = np.ascontiguousarray(c[:,:1]-c)
    w = width[ids]
    eligible = np.ascontiguousarray(w<=w[:,:1],dtype=np.uint8)
    k, x, y = coordinates(ids,ranks,c,nrows,record)
    mass = np.zeros(J*NP*NR)
    for off,wgt in [(0,(1-x)*(1-y)), (1,(1-x)*y), (NR,x*(1-y)), (NR+1,x*y)]:
        mass += np.bincount((k+off).ravel(),weights=wgt.ravel(),minlength=len(mass))/k.size
    f = audit_oracle()
    metric = np.maximum(mass,1e-8)

    def go(v):
        g = np.zeros(len(mass))
        val = f(len(k),k.shape[1],NR,k,x,y,losses,eligible,v,SOFT_T,g)
        return val,g

    v = np.zeros(len(mass))
    y_pos = v.copy()
    momentum = 1.
    step = .06
    for _ in range(STEPS):
        fy, grad = go(y_pos)
        for _ in range(30):
            nxt = project(y_pos-step*grad/metric,mass,metric)
            fn, _ = go(nxt)
            direction = nxt-y_pos
            quad = grad@direction + (metric@direction**2)/(2*step)
            if fn <= fy + quad + 1e-12:
                break
            step *= .5
        nm = (1+np.sqrt(1+4*momentum*momentum))/2
        y_pos = nxt+(momentum-1)/nm*(nxt-v)
        v = nxt
        momentum = nm
        step = min(1.,step*1.12)
    return v, {'steps':STEPS, 'training_pooled_honest_size':float(mass@v),
               'training_soft_harm':float(go(v)[0])}


def lookup(scores, reference):
    return np.concatenate([100*np.searchsorted(reference[:,j],scores[:,j],side='right')/len(reference) for j in range(J)])


def get_development(sim):
    with np.load(sim.run/'bank.npz') as f, np.load(sim.run/'development_outcomes.npz') as dev:
        dscore = f['dev_scores']
        dwidth = f['dev_widths']
        ref = np.sort(dev['sorted_scores'],axis=0)
        assert dscore.shape==dwidth.shape and dscore.shape[1]==J
    return dscore,dwidth,ref


def sim_blocks(sim,n,seed,count,threads,block=1500):
    for off in range(0,n,block):
        a = sim.bank(min(block,n-off),seed,count,threads,off)
        yield a[:,:,0],a[:,:,1]


def fit(sim, tag, work, threads):
    seed = seed_for(tag)
    dscore,dwidth,ref = get_development(sim)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        np.savez(t/'bank.npz',eval_scores=dscore,eval_widths=dwidth)
        (t/'partitions.npz').write_bytes((sim.run/'partitions.npz').read_bytes())
        train = Simulator(t)
        ids, ranks = train.bank(TRAIN_POOLS,seed+1,B,threads).transpose(2,0,1)
        feature = lookup(dscore,ref)
        tables = {}
        fit_info = {}
        for record in ('fresh','rank'):
            tables[record], fit_info[record] = fit_table(ids,ranks,feature,train.width,train.nrows,record)
    with np.load(sim.run/'bank.npz') as f:
        prospective_feature = lookup(f['eval_scores'],ref)
    size_samples = {record:[] for record in tables}
    for ids,ranks in sim_blocks(sim,SIZE_POOLS,seed+2,B,threads):
        feature = prospective_feature[ids]
        for record,table in tables.items():
            pp = flag(table,ids,ranks,feature,sim.nrows,record)
            size_samples[record].append(pp.mean(1))
    calib = dict(tag=tag,training_pools=TRAIN_POOLS,size_pools=SIZE_POOLS,base_seed=seed,
                 fit=fit_info,settings={'k':369,'B':B,'policy':'pointwise width','minimum_worthwhile_gain':MWG,
                                        'size_error_per_audit':SIZE_ERROR,'primary_lower_error':LOWER_ERROR})
    for record in tables:
        size = np.concatenate(size_samples[record])
        honest = interval(size,1,SIZE_ERROR)
        honest['size_scale'] = min(1.,ALPHA/max(honest['interval'][1],ALPHA))
        calib[record] = honest
    np.savez_compressed(work/'fitted.npz',**tables,feature=prospective_feature)
    save(work/'frozen_audits.json',calib)
    print(tag, 'frozen audits (no final outcomes)', {r:calib[r] for r in tables}, flush=True)


def pooled_outcomes(sim):
    with np.load(sim.run/'bank.npz') as f, np.load(sim.run/'outcomes.npz') as hold:
        truth = lookup(f['eval_scores'],np.sort(hold['sorted_scores'],axis=0))
        held_width = hold['mean_width_at_eval_cutoff']
        assert held_width.shape == f['eval_scores'].shape
        # The 369th of 400 cannot exceed the reservoir's 32nd largest.
        # Taking the maximum over families gives a bound on every delivered set.
        upper_cut = np.partition(f['eval_scores'],-32,axis=0)[-32]
        width_upper = held_width[f['eval_scores']<=upper_cut].max()
    return truth,held_width.T.ravel(),float(width_upper)


def evaluate(sim, tag, work, threads):
    seed = seed_for(tag)
    calib = json.loads((work/'frozen_audits.json').read_text())
    truth, held_width, maxwidth = pooled_outcomes(sim)
    names = ('honest', 'no_audit', 'fresh','rank')
    measures = {r:[] for r in names}
    with np.load(work/'fitted.npz') as trained:
        for ids,ranks in sim_blocks(sim,EVAL_POOLS,seed+3,B,threads):
            c = truth[ids]; w = sim.width[ids]; target_w = held_width[ids]
            ell = c[:,:1]-c
            valid = w<=w[:,:1]
            rows = np.arange(len(ids))
            measures['honest'].append(np.column_stack((np.zeros(len(ids)),np.ones(len(ids)),c[:,0],target_w[:,0])))
            for record in names[1:]:
                f = (np.zeros_like(c) if record=='no_audit' else
                     calib[record]['size_scale']*flag(trained[record],ids,ranks,trained['feature'][ids],sim.nrows,record))
                i = np.argmax(np.where(valid,(1-f)*ell,-np.inf),axis=1)
                a = 1-f[rows,i]
                measures[record].append(np.column_stack((a*ell[rows,i],a,a*c[rows,i],a*target_w[rows,i])))
        actual_size = {r:[] for r in ('fresh','rank')}
        for ids,ranks in sim_blocks(sim,SIZE_POOLS,seed+6,B,threads):
            for r in actual_size:
                f = calib[r]['size_scale']*flag(trained[r],ids,ranks,trained['feature'][ids],sim.nrows,r)
                actual_size[r].append(f.mean(1))
    arrays = {k:np.concatenate(v) for k,v in measures.items()}
    results = {}
    for record, a in arrays.items():
        results[record] = {
            'worst_signed_loss_per_submission':interval(a[:,0],100),
            'withheld':interval(1-a[:,1],1),
            'absolute_coverage_delivered_pct':ratio(a[:,2],a[:,1],100.),
            'mean_set_size_delivered':ratio(a[:,3],a[:,1],maxwidth)}
        if record in actual_size:
            results[record]['holdout_honest_size'] = interval(np.concatenate(actual_size[record]),1)
    paired = interval(arrays['fresh'][:,0]-arrays['rank'][:,0],200.)
    save(work/'comparisons.json', {'tag':tag,'B':B,'held_out_pools':EVAL_POOLS,'maxwidth':maxwidth,
                                  'results':results,'fitted_fresh_minus_rank':paired})
    top=results['rank']['worst_signed_loss_per_submission']['interval'][1]
    print(tag, 'rank worst upper',top,'rank honest size',results['rank']['holdout_honest_size'],flush=True)


def subset_mass(m, b=B):
    den = math.comb(m-1,b-1)
    return np.array([math.comb(m-j-2,b-2)/den if m-j-2>=b-2 else 0.
                     for j in range(m)], float)


def lower(sim, tag, work, threads):
    seed = seed_for(tag)
    truth, held_width, width_max = pooled_outcomes(sim)
    calib = json.loads((work/'frozen_audits.json').read_text())
    rng = np.random.default_rng(seed+5)
    m = LOWER_BANK
    p = np.zeros(J*sim.nrows,np.int64)
    h = np.zeros(J*sim.nrows,np.float64)
    envelope = np.empty((len(LAGRANGE),LOWER_POOLS,2))
    fn = witness_oracle()
    ms = subset_mass(m)
    witness = []
    offset = 0
    with np.load(work/'fitted.npz') as trained:
        for ids,rs in sim_blocks(sim,LOWER_POOLS,seed+4,m,threads):
            q = np.ascontiguousarray(trained['feature'][ids])
            t = np.ascontiguousarray(truth[ids])
            w = np.ascontiguousarray(sim.width[ids])
            flags = np.ascontiguousarray(calib['fresh']['size_scale']*flag(trained['fresh'],ids,rs,q,sim.nrows,'fresh'))
            grade = np.ascontiguousarray(np.rint((q-CENTER[0])/.25).clip(0,len(CENTER)-1),dtype=np.int32)
            gumbel = NOISE*rng.gumbel(size=q.shape)
            accum = np.zeros(q.shape)
            weight = np.zeros(q.shape)
            fn(len(ids),m,len(CENTER),threads,grade,gumbel,flags,q,t,w,ms,CENTER,accum,weight)
            assert np.allclose(weight.sum(1),1.)
            admit = weight*(1-flags)
            witness.append(np.column_stack(((accum*(1-flags)).sum(1),admit.sum(1),
                                            (admit*t).sum(1),(admit*held_width[ids]).sum(1))))
            size = len(ids)
            np.add.at(p,ids.ravel(),1)
            np.add.at(h,ids.ravel(),accum.ravel())
            for ix, lam in enumerate(LAGRANGE):
                envelope[ix,offset:offset+size,0] = np.minimum(accum,lam/m).sum(1)
                envelope[ix,offset:offset+size,1] = np.maximum(accum,lam/m).sum(1)
            offset += size
    assert offset==LOWER_POOLS
    h /= offset
    honest = p/(offset*m)
    report = []
    for ix, lam in enumerate(LAGRANGE):
        lo,hi = envelope[ix].T
        def var_bound(center):
            return np.maximum((lo-center)**2,(hi-center)**2).sum()/(offset-1)
        c = minimize_scalar(var_bound,bounds=(float(lo.min()),float(hi.max())),method='bounded').x
        rad = radius(var_bound(c),offset,200.+lam,LOWER_ERROR/len(LAGRANGE))
        dual = np.minimum(h,lam*honest).sum()-lam*ALPHA
        report.append({'lambda':lam,'empirical_dual':dual,'radius':rad,'lower':dual-rad})
    res = max(r['lower'] for r in report)
    upper = json.loads((work/'comparisons.json').read_text())['results']['rank']['worst_signed_loss_per_submission']['interval'][1]
    diag = np.concatenate(witness)
    witness_result = {'loss_per_submission':interval(diag[:,0],200.),
                      'withheld':interval(1-diag[:,1],1.),
                      'absolute_coverage_delivered_pct':ratio(diag[:,2],diag[:,1],100.),
                      'mean_set_size_delivered':ratio(diag[:,3],diag[:,1],width_max)}
    save(work/'optimum_fresh_lower.json',
         {'tag':tag,'pools':offset,'bank':m,'noise':NOISE,'terms':report,
          'fresh_lower_witness_facing_the_fitted_fresh_audit':witness_result,
          'lower_worst_harm_every_fresh_audit':res,
          'upper_trained_rank_worst_harm':upper,'improvement_lower':res-upper,
          'positive_certificate':bool(res>upper),'material_certificate':bool(res-upper>MWG)})
    print(tag, 'fresh lower', res, 'rank upper', upper, 'improvement lower', res-upper,flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage',choices=['fit','evaluate','lower'])
    ap.add_argument('tag',choices=DATASETS)
    ap.add_argument('--input',type=Path)
    ap.add_argument('--work',type=Path)
    ap.add_argument('--threads',type=int,default=4)
    args = ap.parse_args()
    sim = Simulator(args.input or ROOT/args.tag)
    out = args.work or (HERE/'results'/args.tag)
    out.mkdir(parents=True,exist_ok=True)
    {'fit':fit,'evaluate':evaluate,'lower':lower}[args.stage](sim,args.tag,out,args.threads)
