# Verifying the first calibration seed

Run from the extracted project root on Linux with Python 3, NumPy and g++ with OpenMP. For optional preparation from raw logits add pandas and SciPy. The benchmark score/width caches and previously fitted auditors are included. Replaying a particular release does not require evaluation coverage; outcome tables are supplied for measuring the coverage differences.

~~~sh
export OPENBLAS_NUM_THREADS=1
python seed_replay/check.py
python seed_replay/core_validate.py
python seed_replay/compare.py cifar100
python seed_replay/compare.py imagenet
python seed_replay/historical.py cifar100
python seed_replay/historical.py imagenet
python seed_replay/cost.py matched
python seed_replay/cost.py explicit
python seed_replay/cost_single.py
~~~

historical.py runs the original frozen 3M CIFAR and 1M ImageNet streams and integrates the rank auditor’s randomized alarm probabilities. compare.py reconstructs the first rule using a second implementation on the first 500k searched bundles on each stream and 100k separately seeded honest releases per checkpoint. core_validate.py also checks every candidate in a matched-stream test and an explicit seeded uniform subset sampler. check.py includes a synthetic tied-score control. Exact matches compare the canonical score family and numerical cutoff.

cost.py times single-core batch throughput. cost_single.py makes individual calls on warm in-memory inputs. Timing depends on hardware and software. prep_load.py measures loading the two replay lookup arrays. prep.py measures the optional full study cache rebuild from saved predictions. The raw logits are omitted from the ZIP; public input preparation scripts, source receipts, and setup timings are included. For that optional experiment first obtain CIFAR and ImageNet predictions following prospective/cifar_inputs/README.md and prospective/in_inputs/README.md. Neither input retrieval nor a model forward pass is needed for the primary replay experiments.

The registered sampler state in these streams is 16 bytes and is recorded immediately before any first-attempt scores are returned to the analyst. The ordered original 700-case pool and the immutable protocol data are separate prerequisites. This experiment reproduces the original search under instrumentation. It does not establish provenance for an already published real release with no first-draw record.
