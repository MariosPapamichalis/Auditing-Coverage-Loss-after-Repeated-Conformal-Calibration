# Lower-quarter replay budget sensitivity

With the main experiment's benchmark arrays in hidden/data and the 400-of-700 sampler built in hidden/sample.so, run from the project root:

~~~sh
for ds in cifar imagenet; do
  python cheap_gate/run.py generate "$ds"
done
for ds in cifar imagenet; do
  python cheap_gate/run.py score "$ds"
done
~~~

The frozen plan is in design.md. The generated release-decision tables are hashed before they are joined to the outcome reservoir. The results CSVs contain all three gates, both attempt budgets, paired losses and 95% confidence intervals, and realized set sizes, score changes and internal effort. Cheap gates in deployment would run their designated number of replays. All simulations use the nested prefixes of a common set of 199 to pair results.
