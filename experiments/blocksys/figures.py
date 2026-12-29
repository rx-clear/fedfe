"""Recreate the two data figures and check the values printed in the paper."""
from pathlib import Path
from statistics import mean, median
import csv, json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
import numpy as np
root=Path(__file__).parent
def read(file):
    with (root/'data'/f'{file}.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def save(fig,name):
    fig.savefig(root/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(root/(name+'.png'),dpi=900)
    plt.close(fig)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.8,'axes.titlesize':8.6,
   'axes.labelsize':7.6,'xtick.labelsize':7.3,'ytick.labelsize':7.2,'axes.spines.top':False,
   'axes.spines.right':False,'axes.linewidth':.58,'lines.linewidth':1.15,
   'axes.axisbelow':True,'pdf.fonttype':42,'axes.edgecolor':'#4d5560',
   'xtick.major.size':2,'ytick.major.size':2,'xtick.major.pad':2,'ytick.major.pad':2})
dark='#182638'
blue='#156579'
orange='#a7411b'
tasks=['BreastMNIST','PneumoniaMNIST','VesselMNIST3D']
x=['Breast','Pneumonia','Vessel 3D']
rr=read('rounds')
assert len(rr)==8820
fig,axes=plt.subplots(1,2,figsize=(4.74,2.04))
fig.subplots_adjust(left=.087,bottom=.19,top=.81,right=.99,wspace=.35)
for j,ax in enumerate(axes):
    ax.grid(axis='y',color='#d4dadd',linewidth=.45)
    ax.set_xticks(range(3),x)
    ax.set_title(['(a) Rounds with a retry','(b) Mean rounding error'][j],loc='left',weight='semibold',pad=9)
    ax.set_xlim(-.48,2.48)
for k,name in enumerate(tasks):
    part=[r for r in rr if r['dataset']==name and r['case']=='reviewed']
    assert len(part)==1470 and all(r['final']==r['oracle'] for r in part)
    assert all(float(r['mae_provisional'])>=float(r['mae_final'])-1e-12 for r in part)
    before=[];after=[];counts=[]
    for seed in range(101,131):
        subset=[r for r in part if int(r['seed'])==seed]
        assert len(subset)==49
        before.append(mean(float(r['mae_provisional'])*1000 for r in subset))
        after.append(mean(float(r['mae_final'])*1000 for r in subset))
        counts.append(sum(int(r['extra_uploads'])//4 for r in subset))
    base=[r for r in rr if r['dataset']==name and r['case']=='original']
    mismatches=sum(r['final']!=r['oracle'] for r in base)
    assert mismatches==[204,311,0][k] and sum(counts)==[201,303,0][k]
    print(name,mismatches,sum(counts),min(counts),max(counts),mean(before),mean(after))
    for c in sorted(set(counts)):
        m=counts.count(c)
        axes[0].scatter(k+(np.arange(m)-(m-1)/2)*.022,[c]*m,s=6,
                        color=blue,alpha=.72,lw=0)
    axes[0].plot([k-.26,k+.26],[mean(counts)]*2,color=orange,zorder=5,linewidth=1.7)
    for dx,h,col in [(-.17,mean(before),dark),(.17,mean(after),blue)]:
        axes[1].bar(k+dx,h,width=.30,color=col,hatch='' if dx<0 else '///',edgecolor='white',lw=.25)
axes[0].set_ylim(-2,52);axes[0].set_yticks([0,10,20,30,40,49])
axes[0].set_ylabel('Count per seed')
axes[1].set_ylabel(r'MAE ($\times 10^{-3}$)')
axes[1].set_ylim(0,1.35)
axes[1].set_yticks([0,.25,.50,.75,1])
from matplotlib.patches import Patch
axes[1].legend(handles=[Patch(facecolor=dark,label='Initial'),Patch(facecolor=blue,edgecolor='white',lw=0,hatch='///',label='Final')],frameon=False,loc='upper left',fontsize=7.2,ncol=2,handlelength=1.05,columnspacing=1,handletextpad=.4,borderpad=.1)
save(fig,'scale')
s=read('delivery')
assert len(s)==40
sizes=[5,10,20,30,50]
fig,axes=plt.subplots(1,2,figsize=(4.74,2.24))
fig.subplots_adjust(left=.104,bottom=.29,top=.84,right=.988,wspace=.36)
for i,(ax,key,factor,unit,title) in enumerate(zip(axes,['selected_B','online_s'],[2**-20,1],['Volume (MiB)','Time (s)'],['(a) Measured messages','(b) Online computation'])):
    ax.set_title(title,loc='left',weight='semibold',pad=9)
    ax.grid(axis='y',color='#d4dadd',linewidth=.45)
    for mode,c,sty,mark,label in [('original',dark,'-','o','Full list, all holders'),('both',blue,'--','s','Tree, five holders')]:
        vals=np.array([[float(next(r[key] for r in s if r['dataset']==task and r['mode']==mode and int(r['n'])==n))*factor for task in tasks] for n in sizes])
        mid=np.median(vals,axis=1)
        ax.errorbar(sizes,mid,yerr=[mid-vals.min(axis=1),vals.max(axis=1)-mid],color=c,marker=mark,linestyle=sty,ms=3.9,mfc='white',mew=.9,elinewidth=.6,capsize=1.9,label=label)
        if mode=='original': base=vals
        else:print(key,mid,np.median(100*(1-vals/base),axis=1))
    ax.set_ylabel(unit); ax.set_xlabel('Candidates',labelpad=1.8)
    ax.set_xlim(2.5,53);ax.set_xticks(sizes);ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(5,integer=True))
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center',frameon=False,bbox_to_anchor=(.53,-.01),fontsize=7.6)
save(fig,'delivery')
