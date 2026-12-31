"""Step 06: reject inference. A model trained on approved loans has never seen the applicants who were declined.
Window: applications 2012-01..2013-10, when rejected applications still report a FICO score.
Only four fields exist for both groups: amount requested, FICO, debt-to-income ratio and employment length.
(1) How different are the declined applicants, and how much of them lies inside the range the approved loans cover?
(2) Two standard corrections, inverse-propensity weighting and fuzzy augmentation, against the approved-only model.
The true outcome of a declined applicant is never observed, so (2) can show how much conclusions move, not which model is right."""
import sys,glob
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import *
lo,hi=pd.Timestamp(REJECT_WINDOW[0]+'-01'),pd.Timestamp(REJECT_WINDOW[1]+'-01')+pd.offsets.MonthEnd(0)
C=['loan_amnt','fico','dti','emp_length']
parts=[]
for f in sorted(glob.glob(str(WORK/'accepted_2007_to_2018Q4/*.parquet'))):
    c=pd.read_parquet(f,columns=['issue_d','application_type','loan_status','loan_amnt','fico_range_low','dti','emp_length','term']);parts.append(c[(c.issue_d>=lo)&(c.issue_d<=hi)&(c.application_type=='Individual')])
acc=pd.concat(parts,ignore_index=True).rename(columns={'fico_range_low':'fico','issue_d':'date'})
acc['bad']=np.where(acc.loan_status.isin(['Charged Off','Default']),1.,np.where(acc.loan_status.eq('Fully Paid'),0.,np.nan));n_un=int(acc.bad.isna().sum());acc=acc.dropna(subset=['bad'])
parts=[]                                                            # filtered part by part: 27.6 million rows do not fit in memory
for f in sorted(glob.glob(str(WORK/'rejected_2007_to_2018Q4/*.parquet'))):
    c=pd.read_parquet(f,columns=['app_d','risk_score','dti','loan_amnt','emp_length','policy_code']);parts.append(c[(c.app_d>=lo)&(c.app_d<=hi)&(c.policy_code==0)])
rej=pd.concat(parts,ignore_index=True).rename(columns={'risk_score':'fico','app_d':'date'});del parts;n_rej=len(rej)
rej=rej[rej.fico.between(300,850)&rej.dti.between(0,200)&(rej.loan_amnt>0)];print('accepted',len(acc),'unresolved dropped',n_un,'| rejected',n_rej,'with usable score and DTI',len(rej))
acc['accepted']=1;rej['accepted']=0;rej['bad']=np.nan;z=pd.concat([acc[C+['date','accepted','bad']],rej[C+['date','accepted','bad']]],ignore_index=True)
# ---------------------------------------------------------------- (1) who gets declined
desc=z.groupby('accepted')[C].describe(percentiles=[.05,.5,.95]).stack(0,future_stack=True).reset_index().rename(columns={'level_1':'field'});desc.to_csv(RES/'06_accepted_vs_rejected.csv',index=False)
lim=dict(fico=acc.fico.quantile(.005),dti=acc.dti.quantile(.995),loan_amnt=acc.loan_amnt.quantile(.995))
ins=(z.fico>=lim['fico'])&(z.dti<=lim['dti'])&(z.loan_amnt<=lim['loan_amnt']);z['in_support']=ins
r0=z[z.accepted==0];sup=pd.DataFrame([dict(item='declined: FICO below the approved range',share=(r0.fico<lim['fico']).mean()),dict(item='declined: DTI above the approved range',share=(r0.dti>lim['dti']).mean()),
    dict(item='declined: inside the approved range on all three',share=r0.in_support.mean()),dict(item='approval rate, all applications',share=z.accepted.mean()),dict(item='approval rate, inside the approved range',share=z[ins].accepted.mean())])
for k,v in lim.items():sup.loc[len(sup)]=dict(item=f'range limit: {k}',share=v)
sup.to_csv(RES/'06_support.csv',index=False);print(sup.round(3).to_string())
# ---------------------------------------------------------------- (2) corrections, inside the common range only
w=z[z.in_support].copy();w['emp_length']=w.emp_length.fillna(-1)
def binned(x):return np.c_[np.digitize(x.fico,[670,680,690,700,710,725,750]),np.digitize(x.dti,[5,10,15,20,25,30]),np.digitize(x.loan_amnt,[5000,10000,15000,20000,25000]),np.digitize(x.emp_length,[0,1,3,6,10])]
enc=OneHotEncoder(handle_unknown='ignore').fit(binned(w));X=enc.transform(binned(w))
A=(w.accepted==1).to_numpy();fit=A&(w.date<'2013-07-01').to_numpy();hold=A&(w.date>='2013-07-01').to_numpy();R=~A;y=w.bad.to_numpy()
def lr(Xm,ym,sw=None):return LogisticRegression(C=1.,max_iter=1000).fit(Xm,ym,sample_weight=sw)
kgb=lr(X[fit],y[fit]);p_kgb=kgb.predict_proba(X)[:,1]
prop=lr(X,A.astype(float));pa=np.clip(prop.predict_proba(X)[:,1],.02,1)
ipw=lr(X[fit],y[fit],1/pa[fit]);p_ipw=ipw.predict_proba(X)[:,1]
models={'Approved only':p_kgb,'Inverse-propensity weighted':p_ipw}
from scipy.sparse import vstack
for k in (1.,1.5,2.):                                               # fuzzy augmentation: each declined applicant enters twice, as bad with weight k*p and as good with the rest
    pr=np.clip(k*p_kgb[R],0,.95);Xa=vstack([X[fit],X[R],X[R]]);ya=np.r_[y[fit],np.ones(R.sum()),np.zeros(R.sum())];sw=np.r_[np.ones(fit.sum()),pr,1-pr]
    models[f'Fuzzy augmentation, declined {k:g}x as risky']=lr(Xa,ya,sw).predict_proba(X)[:,1]
rows=[];ttd=np.ones(len(w),bool);cut=.5
for name,p in models.items():
    thr=np.quantile(p,cut);appr=p<=thr                               # approve the safest half of ALL applicants in range
    rows.append(dict(model=name,auc_holdout_approved=roc_auc_score(y[hold],p[hold]),pred_bad_approved=p[A].mean(),pred_bad_declined=p[R].mean(),pred_bad_all_applicants=p.mean(),
        share_of_new_approvals_previously_declined=float((appr&R).sum()/appr.sum()),decisions_changed_vs_approved_only=float((appr!=(p_kgb<=np.quantile(p_kgb,cut))).mean())))
out=pd.DataFrame(rows);out['actual_bad_approved']=y[A].mean();out.to_csv(RES/'06_reject_inference.csv',index=False);pd.set_option('display.width',250);print(out.round(4).to_string())
co=pd.DataFrame({'bin':enc.get_feature_names_out(['fico','dti','amount','emp']),'approved_only':kgb.coef_[0],'ipw':ipw.coef_[0],'approval_model':prop.coef_[0]});co.to_csv(RES/'06_coefficients.csv',index=False)
g=w.assign(band=pd.cut(w.fico,[0,669,679,689,699,709,724,749,900])).groupby('band',observed=True).agg(applications=('accepted','size'),approval_rate=('accepted','mean'),bad_rate_approved=('bad','mean'));g.to_csv(RES/'06_by_fico_band.csv');print(g.round(3).to_string())
