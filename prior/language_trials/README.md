# Supporting experiments

The current paper uses the numerical results and proofs in these directories. Run each command from the study directory specified below. The local study guides specify dependencies, downloads for raw-data refits, and the commands for reconstructing the reported results from stored inputs.

| Study directory | Analyses and instructions |
| --- | --- |
| `original_audit_games/` | Shared-pool detection, image protection, preventive alternatives and enrollment selection. Start with `README.md` and `PREVIOUS_STUDIES.md`. |
| `original_audit_games/original_studies/01_original_stopping_and_oracles/` | Five-score stopping, fresh-data power bounds and harm. This directory also contains the preliminary score-selection, blinded detection, width-screen and hidden-loss experiments. `score_selection.md`, `blinded_detection.md`, `ordinary/Reproduce.md` and `hidden/Reproduce_pilot.md` give their original procedures. Historical pilot summaries and study results use different stopping rules and should be read with those procedures. |
| `original_audit_games/original_studies/02_cifar_twenty_winners/` | CIFAR-100 best response and width constraint. See `REPRODUCE.md`. |
| `original_audit_games/original_studies/03_imagenet_twenty_winners/` | ImageNet transfer and independent lower bounds. See `imagenet_transfer/REPRODUCE.md`. |
| `original_audit_games/original_studies/04_seed_replay/` | Reconstructing the first rule from an archived generator state. See `seed_replay/REPRODUCE.md`. |
| `original_rank_protection/` | Protection from rank verification on original image checkpoints. See `README.md`. |
| `two_checkpoint_trial/` | Frozen ResNet-50 and ViT-L/16 trials with processed score tables. See `freeze_study/README.md`. |
| `language_trials/` | WildGuardTest and RewardBench 2 audits, development fits and follow-up certificates. See `README.md`. |

Check the exact single-score detection powers from the root of the repository:

```sh
cd prior/original_audit_games
python final_revision/pairedci/minimum_power.py
```

Some optional refits fetch upstream predictions or text. The individual acquisition scripts identify the sources. The main inference scripts work with the distributed score and outcome tables. The salts and keys under the simulation directories reconstruct pseudonymous release IDs and identify which simulated attempts generated a candidate.
