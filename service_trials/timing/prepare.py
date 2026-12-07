"""Materialize identical release streams and registered pools for the two audit paths."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def prepare(study, archive, output):
    folder = archive / study
    sys.path.insert(0, str(folder))
    from panel import FeatureGame

    bank = study == "bank"
    rng = np.random.default_rng(849202 if bank else 849201)
    seal = json.loads((folder / ("SEAL.json" if bank else "seal.json")).read_text())
    hashes = seal["record" if bank else "sources"]
    for name in ("enroll.npz", "fitted.npz" if bank else "policies.npz"):
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == hashes[name]
    data = np.load(folder / "enroll.npz")
    outcome_risk = np.load(folder / ("scenario.npz" if bank else "outcomes.npz"))["risk"]
    policies = np.load(folder / ("fitted.npz" if bank else "policies.npz"))
    pars = {k: np.array(v) for k, v in seal["pars"].items()}
    ranks = np.arange(91, 161, dtype=np.int32)
    artifacts = np.arange(1280, dtype=np.int32)
    id_grid, rank_grid = np.meshgrid(artifacts, ranks, indexing="ij")
    # Use the archived interpolation as written, without initializing a simulation backend.
    g = FeatureGame.__new__(FeatureGame)
    g.risk = outcome_risk
    g.feature_risk = data["feature_risk"]
    g.family = artifacts // 256
    def flags(mode, ids, cts):
        table = policies[mode if bank else mode + "_service"]
        return np.clip(g.flags(ids, cts, pars, table, mode), 0, 1)

    flag = flags("rank", id_grid, rank_grid)
    lo, hi = flag.min(1), flag.max(1)
    fresh = flags("fresh", artifacts, np.full_like(artifacts, 91))
    costs, scores = data["cost"], data["scores"]
    assert all((scores[:,j]//256 == j).all() for j in range(5))
    path = output / study
    path.mkdir(parents=True, exist_ok=True)
    def save(name, a, kind):
        np.asarray(a, dtype=kind).tofile(path / name)
    save("rank.bin", flag, "<f8")
    save("fresh.bin", fresh, "<f8")
    save("low.bin", lo, "<f8")
    save("high.bin", hi, "<f8")
    total, block = 12000, 1000
    modes = np.zeros(total, dtype=bool)
    for i in range(0, total, block):
        modes[i + rng.choice(block, 100, replace=False)] = True
    coins = rng.random(total)
    save("coins.bin", coins, "<f8")
    honest, searched = np.empty(total,dtype=np.int32), np.empty(total,dtype=np.int32)
    honest_rank, searched_rank = np.empty_like(honest), np.empty_like(honest)
    with (path / "pools.bin").open("wb") as out:
        for a in range(total):
            pool = scores[rng.integers(len(scores), size=160)]
            np.asarray(pool, dtype="<u2").tofile(out)
            # Only the first candidate is needed on honest-only lists. Unused draws are independent.
            attempts = 20 if modes[a] else 1
            draws = np.stack([rng.choice(160, 96, replace=False) for i in range(attempts)])
            cutoffs = np.partition(pool[draws], 90, axis=1)[:, 90, :]
            families = np.argmin(costs[cutoffs], axis=1)
            ids = cutoffs[np.arange(attempts), families]
            r = np.sum(pool[:,families] <= ids, axis=0)
            assert (91<=r).all() and (r<=160).all()
            honest[a] = ids[0]
            honest_rank[a] = r[0]
            f = flag[ids,r-91]
            val = (1-f)*(outcome_risk[ids]-outcome_risk[ids[0]]) + .01*f
            val[costs[ids]>costs[ids[0]]] = -np.inf
            ties = val >= val.max()-1.e-12
            sel = np.argmax(np.where(ties,(hi-lo)[ids],-np.inf))
            searched[a] = ids[sel]
            searched_rank[a] = r[sel]
    for pi, ids, ref_ranks in [(0,honest,honest_rank),(10,searched,searched_rank)]:
        save(f"ids{pi}.bin",ids,"<u4")
        # Reference flags are computed by the original interpolation on the selected ranks.
        save(f"expected{pi}.bin",coins<=flags("rank",ids,ref_ranks),"<u1")
        save(f"expected_fresh{pi}.bin",coins<=flags("fresh",ids,ref_ranks),"<u1")
        save(f"ranks{pi}.bin",ref_ranks,"<u4")
    print(study, "prepared", total, "bound pools and matching workloads")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=["bank","imagenetv2"])
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    prepare(args.study,args.archive,args.output)
