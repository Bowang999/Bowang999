"""Step 15: 按相同可观察账龄比较的监控。回答：分数分布稳定时，风险为什么仍可恶化。
代理口径：坏账的“最后还款月账龄”≤12 记为早期坏账。它不是违约日，真正核销大约再晚 5 个月，所以这个指标要放款后约 18 个月才看得到。
缺失的最后还款月 = 一次都没还过（按账龄 0 计）；另给出剔除缺失、把逾期 31-120 天也算坏的两种敏感性口径。"""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parent))
from decision_lib import *
s=pd.read_parquet(WORK/'scores.parquet',columns=['id','month','split','bad','p_lgbm','fico']).merge(pd.read_parquet(WORK/'model_data.parquet',columns=['id','loan_status','mob_last_pymnt','revol_util','dti','loan_to_income','acc_open_past_24mths','annual_inc']),on='id',validate='1:1')
if SMOKE:s=s[pd.util.hash_pandas_object(s.id,index=False)%20==0].copy()
s=s[s.month<='2017-06'].copy();s['q']=pd.PeriodIndex(s.month,freq='M').asfreq('Q').astype(str);st=s.loan_status.astype(str);co=st.isin(['Charged Off','Default']);m=s.mob_last_pymnt
s['e']=(co&(m.fillna(0)<=12)).astype(float);s['e_nomiss']=(co&(m<=12)).astype(float);s['e_late']=((co|st.eq('Late (31-120 days)'))&(m.fillna(0)<=12)).astype(float)
tr=s[s.split=='train'];ed=np.r_[-np.inf,np.unique(np.quantile(tr.p_lgbm,np.arange(.05,1,.05))),np.inf];s['band']=pd.cut(s.p_lgbm,ed,labels=False);tr=s[s.split=='train']
rate0=tr.groupby('band').e.mean();sh0=tr.band.value_counts(normalize=True).sort_index();tot0=tr.e.mean()
def psi(a,b):a=np.clip(a,1e-4,None);b=np.clip(b,1e-4,None);return float(((b-a)*np.log(b/a)).sum())
def vpsi(c,g):
    e=np.r_[-np.inf,np.unique(np.quantile(tr[c].dropna(),np.arange(.1,1,.1))),np.inf];f=lambda z:np.r_[np.histogram(z.dropna(),e)[0],z.isna().sum()]/len(z);return psi(f(tr[c]),f(g[c]))
rows=[]
for q,g in s.groupby('q'):
    sh=g.band.value_counts(normalize=True).reindex(rate0.index).fillna(0);r=g.groupby('band').e.mean().reindex(rate0.index).fillna(0)
    rows.append(dict(quarter=q,split=g.split.iloc[0],loans=len(g),early_bad=g.e.mean(),early_bad_excl_missing=g.e_nomiss.mean(),early_bad_incl_late=g.e_late.mean(),expected_from_score=float((sh*rate0).sum()),mix_effect=float(((sh-sh0)*rate0).sum()),within_band_effect=float((sh*(r-rate0)).sum()),total_change=g.e.mean()-tot0,
        actual_to_expected=g.e.mean()/float((sh*rate0).sum()),mean_pd=g.p_lgbm.mean(),score_psi=psi(sh0.to_numpy(),sh.to_numpy()),auc_early=roc_auc_score(g.e,g.p_lgbm),**{'psi_'+c:vpsi(c,g) for c in ('fico','dti','revol_util','loan_to_income','acc_open_past_24mths')}))
R=save(pd.DataFrame(rows),'15_monitoring_aligned.csv');pd.set_option('display.width',250);print(R[['quarter','split','early_bad','early_bad_excl_missing','early_bad_incl_late','expected_from_score','mix_effect','within_band_effect','actual_to_expected','score_psi','auc_early']].round(4).to_string())
assert np.allclose(R.mix_effect+R.within_band_effect,R.total_change)
# 报警规则对比：PSI>0.1 与 实际/预期>1.2；后者的“可见季度”要加 6 个季度（18 个月）的观察滞后
o=R[R.split!='train'];p1=o[o.score_psi>.1];p2=o[o.actual_to_expected>1.2];A=[dict(rule='分数 PSI > 0.1',first_quarter=p1.quarter.iloc[0] if len(p1) else '从未触发',visible_from='放款当季'),dict(rule='早期坏账 实际/预期 > 1.2',first_quarter=p2.quarter.iloc[0] if len(p2) else '从未触发',visible_from=str(pd.Period(p2.quarter.iloc[0],'Q')+6) if len(p2) else '-')]
print(save(pd.DataFrame(A),'15_alarm_comparison.csv').to_string())
b=s[s.split!='train'].assign(per=lambda x:np.where(x.month>='2016-07','2016H2-2017H1','2014H2-2016H1')).groupby(['band','per']).e.mean().unstack();b['train']=rate0;print(save(b.reset_index(),'15_within_band_rates.csv').iloc[::4].round(4).to_string())
