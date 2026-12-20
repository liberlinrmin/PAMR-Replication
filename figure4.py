"""Plot aggregate results only. Matplotlib 3.11.2."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
def rows(n):
    with (D/'tables'/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.hashsalt':'pamr-z3-review','svg.fonttype':'path',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#A6B2BE','xtick.color':'#394853','ytick.color':'#293E50','axes.labelcolor':'#24384D'})
fig,(a,b)=plt.subplots(1,2,figsize=(10.6,3.85))
fig.subplots_adjust(left=.113,right=.969,bottom=.255,top=.77,wspace=.45)
ink='#182D42';blue='#0072B2';orange='#C44E00';grey='#677785';light='#E2E9ED'
for ax,h,t,sub in [(a,'A','Error difference at 75% coverage','C17 minus Max-support, percentage points'),(b,'B','Net violations avoided by C17','Expected counts across three models')]:
    pos=ax.get_position()
    fig.text(pos.x0-.075,.895,h,fontsize=13,weight='bold',color=ink)
    fig.text(pos.x0-.04,.895,t,fontsize=11.2,weight='bold',color=ink)
    fig.text(pos.x0-.04,.836,sub,color=grey,fontsize=9.2)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=light,lw=.7)
    ax.axvline(0,lw=1.05,color=grey,ls='--',zorder=1)
    ax.tick_params(axis='y',length=0,pad=7)
    ax.tick_params(axis='x',length=3)
    ax.set_ylim(-.59,3.63)
models=['gemma','qwen','llama','mean']
a.set_yticks([3,2,1,0],['Gemma','Qwen','Llama','Mean'])
a.set_xlim(-1,1.75)
a.set_xticks([-1,-.5,0,.5,1,1.5])
for r in rows('intervals.csv'):
    if r['resampling']!='pair' or r['contrast']!='C17-max':continue
    j=3-models.index(r['model'])
    d,lo,hi=(float(r[x]) for x in ['delta_pp','lo_pp','hi_pp'])
    col=blue if j==0 else ink
    a.errorbar(d,j,xerr=[[d-lo],[hi-d]],capsize=3,fmt='D' if not j else 'o',color=col,ms=6,lw=1.7,zorder=3)
    a.text(d,j+.215,f'{d:+.3f}',ha='center',va='bottom',color=col,fontsize=8.6,weight='bold')
a.set_xlabel('Lower values favor C17',labelpad=8)
a.axhline(.5,color=light,lw=1)
b.set_yticks([3,2,1,0],['1 vote','2 votes','3 votes','Total'])
b.set_xlim(-295,700);b.set_xticks([-200,0,200,400,600])
for i,row in enumerate(rows('vote_strata.csv')):
    for name,dy,col,pat in [('selected',.171,blue,None),('outside',-.171,orange,'///')]:
        v=float(row[name]);y=3-i+dy
        b.barh(y,v,height=.255,color=col,hatch=pat,edgecolor='white',lw=.15)
        label=f'{v:+.2f}'.replace('-','−') if abs(v)>1e-6 else '0'
        b.text(v+(11 if v>=0 else -11),y,label,va='center',ha='left' if v>=0 else 'right',fontsize=8.2,color=ink)
b.axhline(.5,color=light,lw=1)
b.set_xlabel('Positive values favor C17',labelpad=8)
fig.text(.073,.046,'Intervals use 10,000 paired draws within authoring blocks.',color=grey,fontsize=8.2)
b.legend(handles=[Line2D([],[],color=blue,lw=6,label='Selected 75%'),Line2D([],[],color=orange,lw=6,label='Outside selection')],loc='upper center',bbox_to_anchor=(.47,-.326),frameon=False,ncol=2,fontsize=8.7,handlelength=1.4)
fig.savefig(D/'Fig4_Z3.svg',metadata={'Date':None})
fig.savefig(D/'Fig4_Z3.png',dpi=150)
plt.close(fig)

