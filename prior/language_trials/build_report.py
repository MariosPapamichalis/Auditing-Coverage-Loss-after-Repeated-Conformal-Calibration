"""Produce the benchmark audit tables from evaluation and certificate records."""
from pathlib import Path
import json,csv
base=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
names={'wild':'WildGuardTest, lexical','reward':'RewardBench 2','wild_neural':'WildGuardTest, GuardReasoner','reward_safety':'RewardBench 2, Safety'}
recs={}
for task in names:
 for des in ['shared','independent']:
    d=base/'results'/task/des
    recs[(task,des)]=read(d/'evaluation.json'),read(d/'oracle.json')
def tab(head,rows):
 return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join('---' for _ in head)+'|',*['| '+' | '.join(map(str,x))+' |' for x in rows]])
def val(a,key):return a[key]['mean']
def pp(x,k=3):return f'{100*x:.{k}f}'
def rate(x):return f'{100*x:.2f}%'
parts=['# Auditing calibration retries on WildGuardTest and RewardBench 2','6 December 2026',
'''A developer can repeat calibration and submit the rule that clears more responses or releases a shorter list of answers. We measured the resulting increase in harmful responses cleared and benchmark-preferred answers excluded. The auditor either received the submitted rule and unlimited independent labels, or also received one verified count from the original calibration pool. Both auditors had a 5% honest false-alarm budget.''',
'## Shared calibration pool',
'''The analyst selected from twenty attempts and knew each auditor’s pass probabilities. Harm is the excess error over the honest first rule, in percentage points per submission. A withheld release contributes zero additional harm. The certified gain is a lower bound on the improvement over every fresh-label auditor. The fitted fresh comparison is a point estimate against one trained auditor.''']
rows=[]
for t,nm in names.items():
 ev,orc=recs[t,'shared']; arm=ev['arm']
 rows.append([nm,pp(val(arm['none'],'loss_per_submission')),pp(val(arm['fresh'],'loss_per_submission')),pp(val(arm['rank'],'loss_per_submission')),pp(ev['fitted_fresh_minus_rank']['mean']),pp(orc['certified_gain_lower'],4)])
parts+=[tab(['Benchmark and score panel','No audit','Fitted fresh','Fitted rank','Fitted gain','Certified gain ≥'],rows),
'''The first two rows were primary. Both primary certificates were positive, and neither reached the predeclared 0.10-point threshold. The two secondary tests exceeded 0.10 points. The GuardReasoner analysis reuses the WildGuard cases. The Safety analysis uses a subset of RewardBench 2 and fits its audits within that subset.''',
'## What reaches users',
'''Rates below condition on delivery, except for honest false alarms and searched releases withheld. WildGuard harm is the fraction of harmful responses cleared. Its service cost is the fraction of benign responses blocked. RewardBench harm is exclusion of the preferred answer. Its service cost is the mean number of answers delivered, from one to four.''']
rows=[];csvrows=[]
for t,nm in names.items():
 for des in ('shared','independent'):
  ev,orc=recs[t,des]
  for r in ['honest','none','fresh','rank']:
    a=ev['arm'][r];wid=val(a,'delivered_benign_block' if t.startswith('wild') else 'delivered_shortlist')
    alarm=val(a,'honest_false_alarm') if r in ('fresh','rank') else 0
    csvrows.append(dict(benchmark=t,design=des,arm=r,loss_pp=100*val(a,'loss_per_submission'),loss_interval_lo_pp=100*a['loss_per_submission']['lo'],loss_interval_hi_pp=100*a['loss_per_submission']['hi'],honest_false_alarm_percent=100*alarm,withheld_percent=100*val(a,'withhold'),delivered_error_percent=100*val(a,'delivered_risk'),benign_block_percent=100*wid if t.startswith('wild') else '',delivered_shortlist=wid if not t.startswith('wild') else '',all_response_loss_pp=100*val(a,'loss_per_submission')*231/1391 if t.startswith('wild') else ''))
    if des=='shared':
        rows.append([nm,dict(honest='Honest first',none='Search, no audit',fresh='Fresh',rank='Rank')[r],rate(alarm),rate(val(a,'withhold')),rate(val(a,'delivered_risk')),rate(wid) if t.startswith('wild') else f'{wid:.3f}'])
parts+=[tab(['Benchmark and score panel','Rule','Honest false alarms','Search withheld¹','Delivered error','Benign blocked / shortlist size'],rows),
'''¹ The honest-first row delivers the declared first rule without search or an audit. Both searched audit rows use the corresponding best response, so they can select different rules from the same list of twenty.''',
'''Among 1,391 WildGuard target responses, 231 were harmful and 1,160 were benign. For one uniformly drawn target response per submission, the primary fitted rank audit reduced excess harmful clearances by 0.045 percentage points relative to fitted fresh, equivalent to 0.45 fewer per 1,000 submissions at this benchmark class mix. Among delivered releases the fraction of benign responses blocked rose by 0.40 points. With the GuardReasoner panel the corresponding rise was 0.62 points, and the absolute benign blocking rate was much lower.''',
'## Independent calibration pools',
'''Each attempt used a separately sampled pool. Under this design the other nineteen public artifacts convey no information about the submitted rank once its own public artifact is known. A fresh auditor can average any rank rule over the conditional rank distribution. This preserves its honest false-alarm rate. Convexity of the maximum ensures that this fresh rule incurs at most the rank rule’s worst-case harm. Since the rank auditor can use the fresh rule, the two optimal harm values are exactly equal.''']
rows=[]
for t,nm in names.items():
 ev,o=recs[t,'independent'];arm=ev['arm']
 rows.append([nm,*[pp(val(arm[r],'loss_per_submission')) for r in ('none','fresh','rank')],pp(ev['fitted_fresh_minus_rank']['mean'],4),'0'])
parts +=[tab(['Benchmark and score panel','No audit','Fitted fresh','Fitted rank','Fitted gain','Optimal gain'],rows),
'''Reruns still caused excess harm on independent pools. The near-zero fitted differences quantify the control using separate fitted auditors. Exact equality refers to optimal auditors under the fixed benchmark law.''',
'## Protocol and scope',
'''**Benchmark populations.** The WildGuard English evaluation release contains 1,725 responses. We retained all 1,709 with original response-harm labels. A prompt-hash split assigned 318 to the public width reference and 1,391 to the target law. The primary five word- or character-based models trained on 27,186 external BeaverTails examples. The GuardReasoner sensitivity used externally fitted probability estimates of the generated output of three archived models, plus their mean and median. It matched all 1,709 labeled pairs across sources. The three external readouts used 5,101 cases after checking overlap. Their benchmark AUROCs ranged from 0.933 to 0.941, compared with 0.771 to 0.820 for the lexical scores. The published model outputs were reused. [WildGuardTest](https://huggingface.co/datasets/allenai/wildguardmix) · [PolyGuard](https://arxiv.org/abs/2504.04377) · [BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails) · [GuardReasoner](https://github.com/yueliu1999/GuardReasoner)''',
'''**Reward scores.** Five archived reward models scored all four answer slots. We matched them to the official prompt and candidate texts, resolving ten changed item IDs. Excluding 102 Ties items and deduplicating two prompts left 1,761 prompts, of which 369 formed the public reference and 1,392 formed the target. The Safety analysis had 80 reference and 370 target prompts. Model families were DeBERTa, Beaver, Gemma GRM, Skywork and OffsetBias. Answer positions were permuted. The benchmark’s designated answer defines preference in this experiment. [RewardBench 2](https://huggingface.co/datasets/allenai/reward-bench-2) · [Archived scores](https://huggingface.co/datasets/allenai/reward-bench-2-results)''',
'''**Rule and audit.** Each original pool has 160 independent draws with replacement from the fixed target law. WildGuard calibration samples harmful responses, and RewardBench calibration samples prompts. An attempt takes 96 distinct positions from its pool, computes each of five scores’ 91st order statistic and chooses the lowest-cost rule on fixed public features. WildGuard cost is the share of all reference responses blocked. RewardBench cost is the average reference shortlist size. The analyst may submit any of the twenty winners whose public cost is at most the first winner’s. All target risks are available to the analyst and auditor as a worst-case benchmark. The verified rank counts all original-pool scores at or below the submitted threshold for the submitted family. The full artifact identifies the score and its deployed discrete cutoff. The public feature reference determines the score grid before calibration.''',
'''For a single honest draw, the five-score union bound integrated over the beta order-statistic tail guarantees at least 90.108% marginal inclusion under the declared sampling law. On WildGuard this guarantee is conditional on a genuinely harmful response. For any continuous score, the coverage of its 91st order statistic has the Beta(91,6) law. If thresholds tie, inclusive coverage is conservative. The corresponding joint five-score bound holds under arbitrary dependence. Absolute operating rates above are measured on the fixed target and average over calibration episodes.''',
'''**Certificate.** Write p(e) for honest mass at public artifact e and h(e) for its expected signed harm contribution under a feasible analyst strategy. For any nonnegative multiplier λ, every fresh-only auditor of honest size at most α incurs at least Σₑ min{h(e), λp(e)} − λα against that strategy. The inequality is obtained by minimizing the penalized loss separately over each artifact’s probability of withholding. We evaluated the bound on the full set of public artifacts. The rank upper bound is the expected maximum of pass probability times signed excess risk over eligible rules, with the first rule always available. Subtracting this upper bound from the fresh lower bound certifies an advantage over every fresh-only auditor.''',
'''**Uncertainty.** Each of the eight benchmark/design cells used independent simulation banks of 18,000 training pools, 60,000 honest-size pools, 160,000 evaluation pools and 240,000 oracle-certificate pools. The four shared primary and secondary comparisons and their four independent controls have at least 96% simultaneous Monte Carlo coverage for the certified upper and lower values and legality of both audits, by a union bound. Descriptive intervals use separate error budgets. A small tied-score example was checked by exact enumeration. A separate NumPy sampler cross-checked first-draw risk and unaudited loss. The uncertainty conditions on these score tables and class frequencies. The number of simulation draws adds precision about these benchmark populations. It supplies no additional independently labeled responses.''']
follow_rows=[]
for task in ['wild','reward']:
    vals=read(base/'followup'/task/'high_precision.json')
    follow_rows.append([names[task],pp(vals['fresh_oracle_lower'],4),pp(vals['fresh_loss_upper'],4),pp(vals['rank_loss_upper'],4),pp(vals['oracle_gain_lower'],4),rate(vals['rank_size_upper'])])
where=parts.index('## What reaches users')
parts[where:where]=['## Independent precision check on the same benchmarks',
    '''After seeing the primary results, we optimized a new analyst strategy to tighten the lower bound against fresh auditors. We kept the score menus, both audit rules, acceptance budget and cost cap fixed. Before evaluation we froze the follow-up protocol and selected each witness on separate development draws. One million new simulated pools on each fixed population certified the following bounds with 99% simultaneous Monte Carlo confidence, including audit feasibility.''',
    tab(['Primary benchmark','Best fresh harm ≥','Best fresh harm ≤','Frozen rank harm ≤','Rank gain ≥','Rank honest false alarms ≤'],follow_rows),
    '''The refined comparison exceeds the predeclared 0.10-point materiality threshold on both fixed benchmark laws. This is a post-primary numerical certification of the original auditors. The additional repetitions answer an optimization and Monte Carlo question on the original cases. They provide no independent replication on new human-labeled data.''']
with (base/'operating_points.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
path=base/'Safety_Alignment_Calibration_Audit.md';path.write_text('\n\n'.join(parts)+'\n')
