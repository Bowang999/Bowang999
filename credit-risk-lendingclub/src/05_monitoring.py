"""Step 05: what a monitoring team would have seen after the model went live.
(a) population stability (PSI) of the score and of each scorecard variable, by issue quarter, against the training window;
(b) vintage curves: cumulative charge-off rate by months on book for each issue half-year;
(c) ranking power on an outcome that is observable early: charged off with the last payment within 12 months of issue."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import *
s=pd.read_parquet(WORK/'scores.parquet');d=pd.read_parquet(WORK/'model_data.parquet',columns=['id','loan_status','mob_last_pymnt']);s=s.merge(d,on='id',validate='1:1')
s['q']=pd.PeriodIndex(s.month,freq='M').asfreq('Q').astype(str);tr=s[s.split=='train']
def psi(ref,cur,edges):
    a=np.histogram(ref,edges)[0]/len(ref);b=np.histogram(cur,edges)[0]/len(cur);a=np.clip(a,1e-4,None);b=np.clip(b,1e-4,None);return float(((b-a)*np.log(b/a)).sum())
def dec_edges(x):
    e=np.unique(np.quantile(x.dropna(),np.arange(.1,1,.1)));return np.r_[-np.inf,e,np.inf]
rows=[]
for name in ('points','p_lgbm'):
    e=dec_edges(tr[name])
    for q,g in s.groupby('q'):rows.append(dict(item='score: '+('scorecard' if name=='points' else 'LightGBM'),quarter=q,split=g.split.iloc[0],psi=psi(tr[name],g[name],e),mean=g[name].mean()))
cols=json.load(open(RES/'03_chosen.json'))['scorecard_vars'];num=[c for c in cols if c not in CATEGORICAL]
x=pd.read_parquet(WORK/'model_data.parquet',columns=['id']+num).merge(s[['id','q','split']],on='id');xt=x[x.split=='train']
for c in num:
    e=dec_edges(xt[c]);ref=xt[c].fillna(-1e18)
    for q,g in x.groupby('q'):rows.append(dict(item=c,quarter=q,split=g.split.iloc[0],psi=psi(ref,g[c].fillna(-1e18),np.r_[-np.inf,-1e17,e[1:]]),mean=g[c].mean()))
p=pd.DataFrame(rows);p.to_csv(RES/'05_psi_by_quarter.csv',index=False)
top=p[p.quarter.isin(['2015Q4','2016Q4','2017Q4','2018Q4'])].pivot(index='item',columns='quarter',values='psi').sort_values('2018Q4',ascending=False);top.to_csv(RES/'05_psi_summary.csv');print(top.round(3).head(12).to_string())
# (b) vintage curves; a loan counts as charged off in the month after its last payment
s['half']=s.month.str[:4]+np.where(s.month.str[5:7].astype(int)<=6,'H1','H2');co=s.loan_status.isin(['Charged Off','Default']);v=[]
END=pd.Period('2018-09')                                      # charge-offs are recorded about five months after the last payment; data end 2019-03
for h,g in s.groupby('half'):
    last=pd.PeriodIndex(g.month,freq='M').max();maxmob=min(36,(END-last).n)
    if maxmob<6:continue
    m=g.mob_last_pymnt[co[g.index]].fillna(0).clip(lower=0)
    for k in range(0,maxmob+1,3):v.append(dict(issue_half=h,months_on_book=k,cum_chargeoff_rate=float((m<=k).sum()/len(g)),loans=len(g)))
pd.DataFrame(v).to_csv(RES/'05_vintage.csv',index=False)
vt=pd.DataFrame(v).pivot(index='issue_half',columns='months_on_book',values='cum_chargeoff_rate')[[6,12,18,24]];print(vt.round(4).to_string())
# (c) early-default ranking power by quarter (issue months up to 2017-06 have a complete 12-month window)
r=[]
for q,g in s[s.month<='2017-06'].groupby('q'):
    r.append(dict(quarter=q,split=g.split.iloc[0],loans=len(g),early_bad_rate=g.early_bad.mean(),auc_scorecard=roc_auc_score(g.early_bad,g.p_scorecard),auc_lgbm=roc_auc_score(g.early_bad,g.p_lgbm),auc_subgrade=roc_auc_score(g.early_bad,pd.Categorical(g.sub_grade,ordered=True).codes),mean_pred_lgbm=g.p_lgbm.mean(),mean_fico=g.fico.mean(),mean_int_rate=g.int_rate.mean()))
r=pd.DataFrame(r);r.to_csv(RES/'05_early_default_by_quarter.csv',index=False);print(r.round(4).to_string())
