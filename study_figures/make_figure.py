from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
root=Path.cwd()
x=pd.read_csv(root/'hidden/oracle_intervals.csv').query('tau==.25')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.0,'axes.labelsize':8.0,'xtick.labelsize':7.5,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(3.27,1.95))
styles=(('released','#385b82','o',.12,'Fresh'),('released_and_rank','#b64f24','s',-.12,'Fresh + rank'))
groups=[('cifar',5),('imagenet',5),('cifar',20),('imagenet',20)]
for key,col,sym,off,lab in styles:
    for i,(d,b) in enumerate(groups):
        row=x[(x.dataset==d)&(x.B==b)&(x.disclosure==key)].iloc[0]
        l,h=100*row.oracle_lower,100*row.oracle_upper
        y=3-i+off
        ax.plot([l,h],[y,y],lw=2.15,color=col,solid_capstyle='butt',zorder=3)
        ax.vlines([l,h],y-.08,y+.08,lw=1.3,color=col,zorder=3)
    ax.plot([],[],color=col,lw=2.5,label=lab)
ax.set_yticks([3,2,1,0],['CIFAR-100, 5','ImageNet, 5','CIFAR-100, 20','ImageNet, 20'],fontsize=7.3)
ax.set_ylim(-.4,3.45);ax.set_xlim(11.9,20.3);ax.set_xticks(np.arange(12,21,2));ax.set_xlabel('Optimal detection power (%)',labelpad=2)
ax.axhline(1.5,color='#bbc2c6',lw=.6)
ax.grid(axis='x',color='#dfe3e4',lw=.55);ax.tick_params(length=0,pad=2.5)
for side in ax.spines.values(): side.set_visible(False)
fig.subplots_adjust(left=.299,right=.98,top=.8,bottom=.235)
ax.legend(loc='upper right',bbox_to_anchor=(1.04,1.30),fontsize=7.3,ncol=2,handlelength=1.1,columnspacing=1.3,frameon=False,handletextpad=.5)
fig.savefig(root/'study_figures/results_figure.pdf',metadata={'Title':'Certified ranges for maximum detection power'})
