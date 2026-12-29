"""Step 07: three figures from the result tables."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import RES
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':.6,'axes.edgecolor':'#888','figure.dpi':150})
COL={'FICO only':'#8c8c8c','Lender sub-grade':'#d9822b','Scorecard':'#2b6cb0','LightGBM':'#1a7f5a'}
# 1. realised profit on the 2015 test loans when only the safest share is approved
c=pd.read_csv(RES/'04_profit_curve_test.csv');fig,ax=plt.subplots(1,2,figsize=(10,3.8))
for m,g in c.groupby('model',sort=False):
    ax[0].plot(g.approval_rate*100,g.profit_musd,lw=2,color=COL[m],label=m);ax[1].plot(g.approval_rate*100,g.bad_rate*100,lw=2,color=COL[m],label=m)
ax[0].set_xlabel('Share of loans approved, safest first (%)');ax[0].set_ylabel('Realised profit (USD million)');ax[0].set_title('Profit, 2015 loans',loc='left')
ax[1].set_xlabel('Share of loans approved, safest first (%)');ax[1].set_ylabel('Bad rate of approved loans (%)');ax[1].set_title('Bad rate, 2015 loans',loc='left');ax[1].legend(frameon=False)
fig.tight_layout();fig.savefig(RES/'fig1_profit_curve.png');plt.close(fig)
# 2. vintage curves
v=pd.read_csv(RES/'05_vintage.csv');hs=sorted(v.issue_half.unique());fig,ax=plt.subplots(figsize=(6.5,4))
for i,h in enumerate(hs):
    g=v[v.issue_half==h];ax.plot(g.months_on_book,g.cum_chargeoff_rate*100,lw=2,color=plt.cm.Blues(.3+.7*i/(len(hs)-1)));ax.annotate(h,(g.months_on_book.iloc[-1],g.cum_chargeoff_rate.iloc[-1]*100),xytext=(4,0),textcoords='offset points',fontsize=7,va='center',color='#333')
ax.set_xlabel('Months on book');ax.set_ylabel('Cumulative charge-off rate (%)');ax.set_title('Vintage curves by issue half-year (36-month loans)',loc='left');ax.set_xlim(0,40)
fig.tight_layout();fig.savefig(RES/'fig2_vintage.png');plt.close(fig)
# 3. what monitoring saw: score PSI stayed low while early defaults rose
p=pd.read_csv(RES/'05_psi_by_quarter.csv');e=pd.read_csv(RES/'05_early_default_by_quarter.csv');fig,ax=plt.subplots(1,2,figsize=(10,3.8))
for item,col in (('score: scorecard','#2b6cb0'),('score: LightGBM','#1a7f5a'),('revol_util','#d9822b')):
    g=p[p.item==item];ax[0].plot(range(len(g)),g.psi,lw=2,color=col,label=item.replace('score: ','Score, ').replace('revol_util','Input: revolving utilisation'))
q=list(p[p.item=='score: scorecard'].quarter);ax[0].set_xticks(range(0,len(q),4));ax[0].set_xticklabels(q[::4]);ax[0].axhline(.1,color='#bbb',lw=1,ls='--');ax[0].axhline(.25,color='#bbb',lw=1,ls='--')
ax[0].set_ylabel('PSI against the training window');ax[0].set_title('Population stability by issue quarter',loc='left');ax[0].legend(frameon=False,fontsize=8)
ax[1].plot(range(len(e)),e.early_bad_rate*100,lw=2,color='#b83232',marker='o',ms=4);ax[1].set_xticks(range(0,len(e),4));ax[1].set_xticklabels(list(e.quarter)[::4])
ax[1].set_ylabel('Charged off within 12 months (%)');ax[1].set_title('Early default rate by issue quarter',loc='left')
fig.tight_layout();fig.savefig(RES/'fig3_monitoring.png');plt.close(fig);print('figures written')
