# Reproduce the frozen conformal audit study

The archive contains the analysis freeze, the pre-outcome audit hashes, the split score and width arrays, numerical output, and the population proofs and solvers. No images, raw vision checkpoints or GPU are needed for reproduction. The source and model receipts are in `freeze_study/acquisition`.

## Holdout analysis

Use Python 3.12, NumPy 2, SciPy, and a C++17 compiler with OpenMP. To repeat the sealed audit evaluations without changing the original result files, run from the extracted archive root:

```sh
export OPENBLAS_NUM_THREADS=1
for checkpoint in cifar100 imagenet; do
  run_dir="$(mktemp -d)"
  cp "freeze_study/certificates/results/$checkpoint/fitted.npz" "$run_dir/"
  cp "freeze_study/certificates/results/$checkpoint/frozen_audits.json" "$run_dir/"
  python freeze_study/certificates/frozen.py evaluate "$checkpoint" \
      --threads 4 --input "inputs/$checkpoint" --work "$run_dir"
  python freeze_study/certificates/frozen.py lower "$checkpoint" \
      --threads 4 --input "inputs/$checkpoint" --work "$run_dir"
done
python freeze_study/certificates/verify.py
```

Pool indices set the simulation streams, so the results do not depend on thread scheduling. Refit both auditors by calling the same runner with stage `fit` and an independent output directory. The fitting code uses only `bank.npz`, `partitions.npz`, and `development_outcomes.npz`. Keep `outcomes.npz` out of its input directory when repeating the prospective sequence. The archived fit files preserve the two decisions actually evaluated.

The input arrays and provenance hashes are sufficient to audit the released evaluation. To recreate them from raw predictions, use the pinned acquisitions, then run `python freeze_study/prepare.py development CHECKPOINT SOURCE` for each checkpoint, followed by the two default fit commands. In a new working copy, create the audit seal with `python freeze_study/seal.py` before running the corresponding preparation commands with stage `outcomes`. The default directory for the arrays is `/tmp/audit_freeze_input`.

## Population calculations

```sh
python freeze_study/examples/test_dependent_scores.py
python freeze_study/examples/dependent_scores.py --table /tmp/dependent_grid.csv
```

The first command uses independently enumerated ordered lists to verify the exact program for dependent binary scores. The second regenerates the population grid. The aligned continuous-score theorem and the Gaussian experiment are proved in the accompanying LaTeX document. Run `sha256sum -c SHA256SUMS` to verify all archived files.
