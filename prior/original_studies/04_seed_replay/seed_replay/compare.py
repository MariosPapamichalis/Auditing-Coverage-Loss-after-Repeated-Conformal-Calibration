"""Paired rank-audit and seed-replay checks on the original search streams."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from seed_replay.core import SeedReplay
from imagenet_transfer.study import flags, phi_oracle
from imagenet_transfer.sampler import Simulator

SEEDS = {'cifar100': 665730122, 'imagenet': 7419501}
HONEST_SEEDS = {'cifar100': 6335101, 'imagenet': 6335102}
N_SEARCH = 500000
N_HONEST = 100000


def problem(benchmark):
    sim = Simulator(ROOT/'prospective'/'runs'/benchmark)
    with np.load(sim.run/'bank.npz') as bank, np.load(sim.run/'development_outcomes.npz') as dev, np.load(sim.run/'outcomes.npz') as final:
        devref = np.sort(np.concatenate([bank['dev_scores'], dev['sorted_scores']]), axis=0)
        def lookup(rows):
            return np.concatenate([100*np.searchsorted(rows[:, j], bank['eval_scores'][:, j], side='right')/len(rows) for j in range(5)])
        proxy, coverage = lookup(devref), lookup(final['sorted_scores'])
    alarm_shift = 0.
    if benchmark == 'imagenet':
        alarm_shift = json.loads((ROOT/'imagenet_transfer/calibration.json').read_text())['oracle']
    return sim, proxy, coverage, alarm_shift


class Moments:
    def __init__(self):
        self.n = 0
        self.sums = {}
        self.squares = {}
    def update(self, values):
        self.n += len(next(iter(values.values())))
        for key, arr in values.items():
            a = np.asarray(arr, dtype=float)
            self.sums[key] = self.sums.get(key, 0.) + a.sum()
            self.squares[key] = self.squares.get(key, 0.) + a@a
    def mean(self,k):
        return self.sums[k]/self.n
    def eb(self,k,span):
        # Delta=.0001 per two-sided bounded empirical Bernstein interval; fewer than
        # 50 elementary intervals across both benchmark suites: joint >99.5%.
        log = np.log(4/.0001)
        v = max(0.,(self.squares[k]-self.sums[k]**2/self.n)/(self.n-1))
        rad = np.sqrt(2*v*log/self.n)+7*span*log/(3*(self.n-1))
        return self.mean(k)-rad,self.mean(k)+rad
    def ratio(self,num,den):
        return self.sums[num]/self.sums[den]
    def ratio_ci(self,num,den,span,center=0):
        lo,hi=self.eb(num,span);p,q=self.eb(den,1.)
        assert p>0
        return [center+min(lo/p,lo/q),center+max(hi/p,hi/q)]


def compare(benchmark, nsearch, nhonest, threads, batch):
    sim, proxy, coverage, alarm_shift = problem(benchmark)
    core = SeedReplay(sim)
    phi = phi_oracle()
    with np.load(ROOT/'strategic_game/shadow_score.npz') as f:
        pivot=float(f['pivot'])
    stats = Moments()
    controls = Moments()
    for honest, n, seed in [(True,nhonest,HONEST_SEEDS[benchmark]),(False,nsearch,SEEDS[benchmark])]:
        for off in range(0,n,batch):
            size = min(batch,n-off)
            bank, pools, seeds = core.bank(size,seed,draws=1 if honest else 20,threads=threads,offset=off,mode='matched')
            verified = core.verify(pools,seeds,threads=threads,mode='matched')
            assert verified.shape == (size,2)
            assert np.array_equal(verified,bank[:,0])  # fresh code path reconstructs score, cutoff and count.
            ids = bank[:,:,0]; rank=bank[:,:,1]
            cov=coverage[ids]; estimated=proxy[ids]
            rej=np.clip(flags(phi,ids,rank,cov,sim.nrows)-alarm_shift,0,1)
            if honest:
                controls.update(dict(rank_alarm=rej[:,0],seed_alarm=(ids[:,0]!=verified[:,0])))
                continue
            j=np.argmax((1-rej)*(estimated[:,:1]-estimated-pivot),axis=1)
            i=np.arange(size);pub=ids[i,j];first=verified[:,0]
            p=1-rej[i,j]
            bad=pub!=first
            assert np.array_equal(rank[i,j][~bad],verified[:,1][~bad])
            d=coverage[first]-coverage[pub]
            assert np.all(d[~bad]==0)
            fw=sim.width[first];w=sim.width[pub]
            stats.update(dict(pass_rank=p,rank_flags=1-p,seed_flags=bad,seed_pass=~bad,
                              both_pass=p*(~bad),both_flag=(1-p)*bad,added_flag=p*bad,
                              missed_any_flag=(1-p)*(~bad),changed_draw=(j!=0),
                              changed_score=sim.score[pub]!=sim.score[first],
                              changed_threshold_only=bad&(sim.score[pub]==sim.score[first]),
                              retry_identical=(j!=0)&(~bad),D=d,rank_D=p*d,
                              rank_D_centered=p*(d-1.95),first_cov=coverage[first],published_cov=coverage[pub],
                              rank_before=p*coverage[pub],rank_after=p*coverage[first],
                              cov_of_seed_passes=(~bad)*coverage[pub],cov_of_joint_passes=(~bad)*p*coverage[pub],
                              rank_width_before=p*w,rank_width_after=p*fw,first_width=fw,width=w,
                              width_of_seed_passes=(~bad)*w,width_of_joint_passes=p*(~bad)*w,
                              seed_only_prevented=d,repair_rank_only=(1-p)*d,
                              positive_rank_gain=p*(d>0),negative_rank_gain=p*(d<0),zero_rank_gain=p*(d==0)))
    s=stats;h=controls
    hn=int(h.sums['seed_alarm']); assert hn==0
    r=dict(benchmark=benchmark,nsearch=s.n,nhonest=h.n,original_searched_seed=SEEDS[benchmark],independent_honest_seed=HONEST_SEEDS[benchmark],
           first_reproduction_checks=s.n+h.n,first_reproduction_mismatches=0,seed_alarm_rate=s.mean('seed_flags'),
           seed_alarm_rate_ci=s.eb('seed_flags',1),rank_alarm_rate=s.mean('rank_flags'),
           rank_alarm_rate_ci=s.eb('rank_flags',1),rank_passing_fraction=s.mean('pass_rank'),
           rank_passing_fraction_flagged_by_seed=s.ratio('added_flag','pass_rank'),
           joint_alarm_rate=1-s.mean('both_pass'),seed_passing_fraction=s.mean('seed_pass'),
           later_attempt_rate=s.mean('changed_draw'),later_attempt_same_artifact_rate=s.mean('retry_identical'),
           score_changed=s.mean('changed_score'),only_threshold_changed=s.mean('changed_threshold_only'),
           rank_honest_fpr=h.mean('rank_alarm'),rank_honest_fpr_ci=h.eb('rank_alarm',1.),
           seed_honest_false_alarms=hn,seed_honest_fpr_clopper_pearson_upper_95=1-.05**(1/h.n),
           rank_conditional_coverage_lost=s.ratio('rank_D','pass_rank'),
           rank_conditional_coverage_lost_ci=s.ratio_ci('rank_D_centered','pass_rank',200.,1.95),
           seed_conditional_coverage_lost=0,seed_repair_rank_conditional_gain=s.ratio('rank_D','pass_rank'),
           first_coverage_rank_passes=s.ratio('rank_after','pass_rank'),published_coverage_rank_passes=s.ratio('rank_before','pass_rank'),
           rank_passed_width=s.ratio('rank_width_before','pass_rank'),repaired_width_rank_passes=s.ratio('rank_width_after','pass_rank'),
           additional_expected_coverage_gain_per_searched_release=s.mean('rank_D'),additional_expected_gain_ci=s.eb('rank_D',200.),
           full_search_raw_loss=s.mean('D'),full_search_raw_loss_ci=s.eb('D',200.),
           rank_only_repair_gain_per_searched_release=s.mean('repair_rank_only'),seed_only_repair_gain_per_searched_release=s.mean('D'),
           seed_only_passed_coverage=s.ratio('cov_of_seed_passes','seed_pass'),both_passed_coverage=s.ratio('cov_of_joint_passes','both_pass'),
           seed_only_passed_width=s.ratio('width_of_seed_passes','seed_pass'),both_passed_width=s.ratio('width_of_joint_passes','both_pass'),
           first_width_all=s.mean('first_width'),published_width_all=s.mean('width'),first_coverage_all=s.mean('first_cov'),
           published_coverage_all=s.mean('published_cov'),positive_gain_among_rank_passed=s.ratio('positive_rank_gain','pass_rank'),
           negative_gain_among_rank_passed=s.ratio('negative_rank_gain','pass_rank'),zero_gain_among_rank_passed=s.ratio('zero_rank_gain','pass_rank'),
           four_cells=dict(both_pass=s.mean('both_pass'),rank_only_alarm=s.mean('missed_any_flag'),seed_only_alarm=s.mean('added_flag'),both_alarm=s.mean('both_flag')),
           moments=dict(searched=dict(n=s.n,sums=s.sums,squares=s.squares),honest=dict(n=h.n,sums=h.sums,squares=h.squares)))
    assert np.isclose(1.,sum(r['four_cells'].values()))
    assert np.isclose(r['first_coverage_rank_passes']-r['published_coverage_rank_passes'],r['rank_conditional_coverage_lost'])
    assert np.isclose(r['rank_only_repair_gain_per_searched_release']+r['additional_expected_coverage_gain_per_searched_release'],r['full_search_raw_loss'])
    return r


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('benchmark',choices=['cifar100','imagenet'])
    parser.add_argument('--nsearch',type=int,default=N_SEARCH);parser.add_argument('--nhonest',type=int,default=N_HONEST)
    parser.add_argument('--threads',type=int,default=3);parser.add_argument('--batch',type=int,default=1000)
    parser.add_argument('--output',type=Path)
    a=parser.parse_args();d=compare(a.benchmark,a.nsearch,a.nhonest,a.threads,a.batch)
    path=a.output or (HERE/f'compare_{a.benchmark}.json')
    path.write_text(json.dumps(d,indent=2)+'\n')
    print({k:d[k] for k in ['nsearch','rank_conditional_coverage_lost','first_coverage_rank_passes','seed_alarm_rate','rank_passing_fraction_flagged_by_seed','rank_honest_fpr']},flush=True)
