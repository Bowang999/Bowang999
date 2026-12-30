"""Step 11: 严格按时点的稳健性检验。站在 2015-01-01，只能用当时结果已经全部可知的贷款训练。
36 期贷款 + 最后还款到核销约 5 个月（假设）+ 1 个月缓冲 = 放款满 42 个月才算成熟，因此训练批次为 2007-06..2011-06。
数据没有给出结清或核销的确切日期，只有最后还款月，所以“可知日”是保守近似，不当作真实事件日。
三种训练方式，都用同一组当时已有的字段、同一组超参数，在同一个 2015 年样本上比较。"""
import sys,glob
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb
from sklearn.metrics import roc_auc_score,brier_score_loss
sys.path.insert(0,str(Path(__file__).resolve().parent))
from decision_lib import *
F=(WORK/'features.txt').read_text().split();lag=CFG['scenario_months_to_chargeoff']
need=['id','issue_d','term','application_type','loan_status','last_pymnt_d','earliest_cr_line','fico_range_low','annual_inc','loan_amnt','revol_bal']+[f for f in F if f not in('fico','credit_hist_months','loan_to_income','revol_bal_to_income','annual_inc','loan_amnt','revol_bal')]+CATEGORICAL
P=[]
for f in sorted(glob.glob(str(WORK/'accepted_2007_to_2018Q4/*.parquet'))):
    c=pd.read_parquet(f,columns=need);P.append(c[(c.term==TERM_M)&(c.application_type=='Individual')&(c.issue_d<'2012-01-01')])
a=pd.concat(P,ignore_index=True);bad=a.loan_status.astype(str).str.contains('Charged Off|Default');good=a.loan_status.astype(str).str.contains('Fully Paid');a=a[bad|good].copy();a['bad']=bad[a.index].astype(float)
a['month']=a.issue_d.dt.strftime('%Y-%m');a['fico']=a.fico_range_low;a['credit_hist_months']=((a.issue_d-a.earliest_cr_line).dt.days/30.44).astype('float32')
a['loan_to_income']=(a.loan_amnt/a.annual_inc.clip(lower=1)).astype('float32');a['revol_bal_to_income']=(a.revol_bal/a.annual_inc.clip(lower=1)).astype('float32')
old=a[a.month<='2011-06'];miss=old[F].isna().mean();FC=[f for f in F if miss[f]<=.5 and old[f].nunique()>1]
save(pd.DataFrame(dict(feature=F,missing_2007_2011=miss.values,used=[f in FC for f in F])),'11_common_fields.csv');print('当时已有的字段',len(FC),FC)
d=load_loans(['id','month','split','bad','mob_last_pymnt']+F+CATEGORICAL);tr=d[d.split=='train'];te=d[d.split=='test']
m=(tr.month.str[:4].astype(int)-2015)*12+tr.month.str[5:].astype(int)-1+tr.mob_last_pymnt.fillna(0)+np.where(tr.bad==1,lag+1,0)
rng=np.random.default_rng(CFG['seed']);same=tr.iloc[np.sort(rng.choice(len(tr),min(len(old),len(tr)),replace=False))]
SETS={'严格按时点：2007-06..2011-06 放款（当时全部成熟）':(old,FC),'错误做法：2013-01..2014-06 中 2015-01 前已出结果的贷款':(tr[m<0],FC),
      '回顾性：2013-01..2014-06，抽样到同样笔数':(same,FC),'回顾性：2013-01..2014-06 全部':(tr,FC),'回顾性：同上，再加 2012 年才有的征信字段':(tr,F)}
def cat(x):
    z=x.copy()
    for c in CATEGORICAL:z[c]=pd.Categorical(z[c].fillna('missing').astype(str),categories=CAT_LEVELS[c])
    return z
rows=[];yt=te.bad.to_numpy()
for n,(x,fs) in SETS.items():
    cs=fs+CATEGORICAL;big=len(x)>1e5;k=lgb.LGBMClassifier(n_estimators=600 if big else 300,learning_rate=.03,num_leaves=15,min_child_samples=max(20,min(1000,len(x)//100)),colsample_bytree=.6,reg_lambda=10,subsample=.8,subsample_freq=1,random_state=CFG['seed'],n_jobs=4,verbose=-1)
    k.fit(cat(x[cs]),x.bad);p=k.predict_proba(cat(te[cs]))[:,1]
    rows.append(dict(training_set=n,train_loans=len(x),features=len(cs),train_bad_rate=x.bad.mean(),auc_2015=roc_auc_score(yt,p),ks_2015=ks(yt,p),brier_2015=brier_score_loss(yt,p),mean_pred=p.mean(),actual=yt.mean(),usable_in_2015_01='是' if n.startswith('严格') else '标签可得但有选择偏差' if n.startswith('错误') else '否，标签当时未知'));print(rows[-1],flush=True)
save(pd.DataFrame(rows),'11_point_in_time.csv')
