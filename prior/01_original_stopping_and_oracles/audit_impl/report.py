"""Make two readable report pages and a compact results table from evaluated files."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from textwrap import fill
BASE=Path(__file__).resolve().parents[1]; O=BASE/'audit_results'; W=BASE/'audit_writeup'
W.mkdir(exist_ok=True)
primary=pd.read_csv(O/'audit_operating_points.csv')
bins=pd.read_csv(O/'audit_harm_bins.csv')
st=pd.read_csv(O/'targetsim_sensitivity.csv')
raw=pd.read_csv(O/'sensitivity.csv')
replay=pd.read_csv(O/'replay_and_matched.csv')
def pick(s,b,o,m):
    return primary.query('stratum==@s and budget==@b and operating_point==@o and method==@m').iloc[0]
order=['cifar_near','cifar_diverse','imagenet_near','imagenet_diverse']
names=['CIFAR-100  ·  near-identical','CIFAR-100  ·  diverse','ImageNet  ·  near-identical','ImageNet  ·  diverse']
out=[]
for code,name in zip(order,names):
    d,menu=code.split('_');s=st.query('dataset==@d and menu==@menu and B==20 and point=="matched"').iloc[0]
    a=pick(code,20,'matched','augmented_minus_fresh'); f=pick(code,20,'matched','fresh');r=pick(code,20,'matched','augmented')
    out.append(dict(benchmark_and_menu=name,primary_fresh=f.alarm_rate,primary_rank=r.alarm_rate,
        difference=a.alarm_rate,ci_low=a.alarm_rate_low,ci_high=a.alarm_rate_high,
        supplemental_fresh=s.fresh,supplemental_rank=s.augmented,delta_supplemental=s.gain,
        locked_false_alarm_fresh=pick(code,1,'locked','fresh').alarm_rate,
        locked_false_alarm_rank=pick(code,1,'locked','augmented').alarm_rate))
tab=pd.DataFrame(out);tab.to_csv(W/'summary.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
ink='#152b44'; teal='#007b79'; orange='#ac521d'; gray='#5b6873'
def text(f,x,y,s,**kw):
    f.text(x,y,s,va='top',color=kw.pop('color',ink),**kw)
def para(f,y,s,width=102):
    text(f,.09,y,fill(s,width),fontsize=10,linespacing=1.5)
def head(f,tag,title):
    text(f,.09,.94,tag,fontsize=10,fontweight='bold',color=teal);text(f,.09,.893,title,fontsize=20,fontweight='bold')
def foot(f,n):
    text(f,.09,.046,'Blinded conformal audit  |  Research pilot',color=gray,fontsize=8);text(f,.88,.046,str(n),color=gray,fontsize=8)
pdf=W/'Blinded_Conformal_Audit_Report.pdf'
with PdfPages(pdf) as pages:
    f=plt.figure(figsize=(8.3,10.7),facecolor='white')
    head(f,'RESULTS','A verified rank exposes repeated recalibration')
    para(f,.832,'Twenty attempts lowered mean coverage from 90.01% to 88.22%. At the same 5% false-alarm rate, the reference auditor detected 27.3% of searched releases. It detected 62.1% with a verified rank from the original 700 labeled examples. The paired gain was 34.8 percentage points (95% interval 31.2 to 37.0).',101)
    text(f,.09,.714,'Detecting the narrowest release from 20 attempts',fontsize=13,fontweight='bold')
    ax=f.add_axes([.38,.465,.53,.205]); y=np.arange(4)[::-1]
    ax.hlines(y,tab.primary_fresh,tab.primary_rank,color='#c8d4da',lw=2.5)
    ax.scatter(tab.primary_fresh,y,color=orange,s=58,zorder=3,label='Public rule + fresh labels')
    ax.scatter(tab.primary_rank,y,color=teal,s=58,zorder=3,label='Also sees the pool rank')
    ax.set_yticks(y,names);ax.set_xlim(0,.8);ax.set_ylim(-.5,3.5);ax.set_xticks([0,.2,.4,.6,.8]);ax.xaxis.set_major_formatter(PercentFormatter(1,0));ax.grid(axis='x',alpha=.18)
    ax.legend(loc='lower right',bbox_to_anchor=(1,1.00),ncol=2,frameon=False,fontsize=8)
    ax.tick_params(axis='y',length=0,pad=7);ax.spines['left'].set_visible(False);ax.spines['bottom'].set_color('#d1d9de')
    text(f,.09,.405,'How much coverage was lost?',fontsize=13,fontweight='bold')
    para(f,.365,'Each release was compared with its own legitimate first draw on separate held-out images. The operating thresholds below were locked on an independent honest reference bank. Actual false alarms averaged 4.69% and 4.76%, respectively.',99)
    ax2=f.add_axes([.09,.155,.83,.13]);ax2.axis('off')
    bb=bins[bins.stratum=='overall'];cells=[]
    for _,v in bb.iterrows():
        cells.append([{'<=0':'None or improved','(0,1]':'Up to 1 point','(1,2]':'1 to 2 points','>2':'Over 2 points'}[v.bin_paired_loss_pp],f'{v.bundles:,}',f'{v.alarm_rate_fresh:.1%}',f'{v.alarm_rate_augmented:.1%}'])
    tt=ax2.table(cellText=cells,colLabels=['Paired loss','Releases','Fresh labels','With rank'],loc='center',cellLoc='left',colLoc='left',colWidths=[.33,.20,.24,.23])
    tt.auto_set_font_size(False);tt.set_fontsize(9.5);tt.scale(1,1.4)
    for (r,c),cell in tt.get_celld().items():
        cell.set_edgecolor('white');cell.set_facecolor(('#e6f0f0' if r==0 else ('#f4f7f8' if r%2 else 'white')));cell.get_text().set_color(ink)
        if r==0:cell.get_text().set_fontweight('bold')
    para(f,.105,'The audit tests whether the claimed one-draw procedure was followed. A flag alone cannot establish that the release harmed coverage or that an operator acted deliberately.',100)
    foot(f,1);pages.savefig(f);plt.close(f)
    f=plt.figure(figsize=(8.3,10.7),facecolor='white')
    head(f,'INTERPRETATION','What the auditor needs')
    text(f,.09,.815,'One verified integer',fontsize=13,fontweight='bold')
    para(f,.780,'The rank counts how many of the original 700 true-label scores fall at or below the released cutoff, using the score actually submitted. The verifier recomputed it from the registered cases. The rank alone detected 61.7% at matched 5% false alarms. Calibration against the full declared tuning procedure accounted for legitimate score selection.')
    text(f,.09,.668,'A stronger comparison',fontsize=13,fontweight='bold')
    para(f,.633,'A supplementary auditor learned from independently generated releases drawn from the evaluation reservoirs. Adding rank still improved detection by 27.0 to 32.5 percentage points across the four settings. This check matters because the primary fresh-data auditor performed poorly on the near-identical CIFAR-100 scores.')
    text(f,.09,.521,'A guarantee for each registered pool',fontsize=13,fontweight='bold')
    para(f,.486,'A custodian with the entire menu and size objective can rerun the honest procedure 199 times on the same pool. The released width has a uniform randomized position among the 200 widths under honest execution. Flagging the smallest ten gives exactly 5% false alarms conditional on the pool. This supplementary audit detected 61.7% of twenty-attempt releases. Its observed false-alarm rate was 5.05%.')
    text(f,.09,.354,'Study design and limits',fontsize=13,fontweight='bold')
    para(f,.319,'Each attempt drew 400 of 700 examples and legitimately selected the smallest mean set from five score settings. The test included 4,000 private-pool draws on each benchmark, paired across both menus and all retry budgets. The auditor received 1,000 fresh labels per bundle. Separate outcome pools comprised 2,200 CIFAR-100 or 11,000 ImageNet examples. The prediction files were committed before the scoring key was opened.')
    para(f,.177,'The study used simulated search histories on real model outputs. Intervals condition on these finite benchmark pools. The result assumes the enrolled pool, width objective, and permitted score menu can be verified. Unknown population shift, undocumented changes to the protocol, and a different selection objective require separate evaluation.')
    foot(f,2);pages.savefig(f);plt.close(f)
print(pdf)
