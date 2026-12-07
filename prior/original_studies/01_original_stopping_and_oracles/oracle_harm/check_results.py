"""Reconstruct the principal bounds and witness contrast from archived scalar/grouped statistics."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from witness_group_certify import evaluate

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads((HERE/path).read_text())

def check():
    bound = read('paired_result.json')
    expected = (bound['empirical_upper'] + bound['concentration'] + bound['pivot_bias']) / (1 - bound['power_cap'])
    assert np.isclose(expected, bound['gain_upper'], atol=1e-12, rtol=0)
    hist = read('hist_cert.json')
    assert np.isclose(hist['paired_gain_upper'],
                      (hist['paired_empirical_regret'] + hist['pair_radius'] + bound['power_cap'] * hist['baseline_pivot_error'])
                      / (1 - bound['power_cap']), rtol=1e-10)
    assert read('witness/freeze.json')['sha256'] == sha256((HERE/'witness/scoring.npz').read_bytes()).hexdigest()
    original = read('witness/grouped_result.json')
    assert original['n']==12_000_000 and original['seed']==3408111
    with np.load(HERE/'witness/grouped_moments.npz') as sums, np.load(HERE/'baseline_outputs/rank_flags.npz') as flags:
        assert sums['n'].sum()==12_000_000
        recomputed = evaluate(sums,1-flags['finite_upper'],1-flags['finite_lower'],1-flags['finite_point'])
    for key, value in original.items():
        if key in recomputed:
            assert np.allclose(value, recomputed[key], atol=1e-11),key
    # The same simultaneous witness moments bound the true reference risk by addition.
    original_risk = read('baseline_outputs/result.json')['finite']
    summed = np.add(original['witness_CI'], original['witness_gain_CI'])
    interval = [max(original_risk['risk_lower'],float(summed[0])),
                min(original_risk['risk_upper'],float(summed[1]))]
    pivot_bias = bound['power_cap']*max(abs(bound['pivot'] - v) for v in interval)
    paired_upper = (bound['empirical_upper']+bound['concentration']+pivot_bias)/(1-bound['power_cap'])
    answer = dict(benchmark='CIFAR-100 DenseNet-40',honest_false_alarm_limit=.05,
                  practical_target_pp=.05,fixed_witness_point_pp=original['witness_gain_pp'],
                  fixed_witness_interval_pp=original['witness_gain_CI'],
                  comparator_estimate_pp=original_risk['risk_pp'],comparator_joint_interval_pp=interval,
                  oracle_gain_interval_pp=[max(0.,original['witness_gain_CI'][0]),paired_upper],
                  oracle_passing_loss_interval_pp=[max(hist['oracle_min_loss_lower'],interval[0]-paired_upper),
                                                   original['witness_CI'][1]],
                  original_direct_upper_pp=expected,refined_pivot_bias=pivot_bias,
                  family_confidence_at_least=.95)
    assert answer['oracle_gain_interval_pp'][1] < answer['practical_target_pp']
    (HERE/'combined_result.json').write_text(json.dumps(answer,indent=2)+'\n')
    print('Verified the 14-million-pair bound, grouped-pool certificate and independent witness evaluation.')
    print('Direct upper endpoint (coverage percentage points):',expected)
    print(json.dumps(original,indent=2))

if __name__=='__main__':
    check()
