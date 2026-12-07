"""Check the paired gain, engineering receipts, and deterministic rule equality on tied scores."""
from pathlib import Path
import sys,json,tempfile
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from imagenet_transfer.sampler import Simulator
from seed_replay.core import SeedReplay
here=root/'seed_replay'
def read(name):return json.loads((here/name).read_text())
def main():
 for bench,expected_gain in [('cifar100',1.9474702714923022),('imagenet',1.8196702919957137)]:
  h=read(f'historical_{bench}.json');ind=read(f'compare_{bench}.json')
  assert np.isclose(h['conditional_gain'],expected_gain)
  assert np.isclose(h['pass_d']/h['pass'],h['conditional_gain'])
  assert np.isclose(h['first_coverage_on_rank_pass']-h['published_coverage_on_rank_pass'],h['conditional_gain'])
  assert np.isclose(h['first_coverage']-h['release_coverage'],h['d'])
  assert np.isclose(h['match_rank_pass']+h['pass_mismatch'],h['pass'])
  assert ind['nhonest']==100000 and ind['seed_honest_false_alarms']==0
  assert ind['first_reproduction_checks']==600000 and ind['first_reproduction_mismatches']==0
  assert ind['rank_conditional_coverage_lost_ci'][0]<h['conditional_gain']<ind['rank_conditional_coverage_lost_ci'][1]
  costs=read('cost_matched.json')['benchmarks'][bench]
  assert costs['stored_seed_bytes_per_release']==16
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp); n=800
  s=np.broadcast_to(np.arange(5,dtype=np.float32),(n,5)).copy();w=np.broadcast_to(np.array([1,1,3,4,5.]),(n,5)).copy()
  np.savez(p/'bank.npz',eval_scores=s,eval_widths=w)
  np.savez(p/'partitions.npz',public=np.arange(100))
  sim=Simulator(p);logged=SeedReplay(sim)
  for mode in ('matched','explicit'):
   a,rows,seed=logged.bank(50,782351,20,2,mode=mode)
   verify=logged.verify(rows,seed,mode=mode)
   assert np.all(a[:,:,0]==0) and np.all(a[:,:,1]==700)
   assert np.all(a==verify[:,None,:])
 print('Verified both paired coverage gains, honest controls and identical artifacts across tied draws.')
if __name__=='__main__':main()
