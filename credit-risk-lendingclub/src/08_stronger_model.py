"""Step 08: can anything beat the step-03 LightGBM out of time?
Fixed before running (2026-12-10): candidates below; the winner is the one with the highest AUC on the VALIDATION window;
it is then refitted on train + validation with 1.2x its validation-chosen number of trees and scored once on the 2015 test loans.
The 2015 test set was already looked at in step 03, so this is no longer an untouched test; that is stated wherever the result is quoted.
XGBoost depends on the build: the same version 3.2.0 gives slightly different trees on Linux (xgboost), Linux (xgboost-cpu) and Windows, so the
validation winner can flip between 'blend' and 'lgbm_fe_slow' (they differ by about 0.0002 AUC). CREDIT_FINAL=blend fixes the original choice; the default is auto.
Resumable: every candidate's predictions are cached in work/08/.   usage: python 08_stronger_model.py [seconds]"""
import os,sys,json,time,warnings
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
import lightgbm as lgb,xgboost as xgb
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import *
warnings.filterwarnings('ignore');T0=time.time();BUDGET=float(sys.argv[1]) if len(sys.argv)>1 else 1e9;C8=WORK/'08';C8.mkdir(exist_ok=True)
d=pd.read_parquet(WORK/'model_data.parquet');d=d[d.split.isin(['train','valid','test'])].reset_index(drop=True);F=(WORK/'features.txt').read_text().split()
X=d[F].astype('float32')
# ---- engineered features: ratios a credit analyst would compute, all from application-time fields
s=lambda a,b:(a/b.where(b>0)).astype('float32')
X['fe_loan_to_bc_limit']=s(d.loan_amnt,d.total_bc_limit);X['fe_loan_to_rev_limit']=s(d.loan_amnt,d.total_rev_hi_lim);X['fe_revbal_to_rev_limit']=s(d.revol_bal,d.total_rev_hi_lim)
X['fe_bal_ex_mort_to_inc']=s(d.total_bal_ex_mort,d.annual_inc);X['fe_cur_bal_to_hi_cred']=s(d.tot_cur_bal,d.tot_hi_cred_lim);X['fe_il_limit_to_inc']=s(d.total_il_high_credit_limit,d.annual_inc)
X['fe_new_acc_share']=s(d.acc_open_past_24mths,d.total_acc);X['fe_open_share']=s(d.open_acc,d.total_acc);X['fe_bc_sat_share']=s(d.num_bc_sats,d.num_bc_tl);X['fe_actv_rev_share']=s(d.num_actv_rev_tl,d.num_rev_accts)
X['fe_monthly_debt']=(d.dti/100*d.annual_inc/12).astype('float32');X['fe_pay_to_inc']=s(d.loan_amnt/36*12,d.annual_inc);X['fe_log_inc']=np.log1p(d.annual_inc).astype('float32')
X['fe_inc_per_acc']=s(d.annual_inc,d.total_acc);X['fe_n_missing']=d[F].isna().sum(axis=1).astype('float32');X['fe_derog_any']=((d.pub_rec.fillna(0)+d.tax_liens.fillna(0)+d.collections_12_mths_ex_med.fillna(0))>0).astype('float32')
FE=[c for c in X if c.startswith('fe_')]
for f in CATEGORICAL:X[f]=d[f].astype('category')
Xn=X.copy()
for f in CATEGORICAL:Xn[f]=X[f].cat.codes.astype('float32')            # integer codes for XGBoost
tr=(d.split=='train').to_numpy();va=(d.split=='valid').to_numpy();te=(d.split=='test').to_numpy();tv=tr|va;y=d.bad.to_numpy()
BASE=F+CATEGORICAL;ALL=BASE+FE
def lgbm(cols,n=4000,**k):return lgb.LGBMClassifier(n_estimators=n,subsample=.8,subsample_freq=1,random_state=0,n_jobs=4,verbose=-1,**k)
CAND={
 'lgbm_step03':        ('lgb',BASE,dict(learning_rate=.03,num_leaves=15,min_child_samples=1000,colsample_bytree=.6,reg_lambda=10)),
 'lgbm_fe':            ('lgb',ALL, dict(learning_rate=.03,num_leaves=15,min_child_samples=1000,colsample_bytree=.6,reg_lambda=10)),
 'lgbm_fe_slow':       ('lgb',ALL, dict(learning_rate=.015,num_leaves=15,min_child_samples=1000,colsample_bytree=.4,reg_lambda=50)),
 'lgbm_fe_shallow':    ('lgb',ALL, dict(learning_rate=.03,num_leaves=5,min_child_samples=2000,colsample_bytree=.4,reg_lambda=50)),
 'xgb_fe_depth3':      ('xgb',ALL, dict(learning_rate=.03,max_depth=3,min_child_weight=100,colsample_bytree=.5,reg_lambda=10)),
 'xgb_fe_depth4':      ('xgb',ALL, dict(learning_rate=.03,max_depth=4,min_child_weight=200,colsample_bytree=.5,reg_lambda=20)),
}
def fit(kind,cols,k,n_fixed=None,rows=tr):
    if kind=='lgb':
        m=lgbm(cols,n_fixed or 4000,**k)
        if n_fixed:m.fit(X.loc[rows,cols],y[rows])
        else:m.fit(X.loc[tr,cols],y[tr],eval_set=[(X.loc[va,cols],y[va])],eval_metric='auc',callbacks=[lgb.early_stopping(150,verbose=False)])
        return m,(n_fixed or m.best_iteration_),m.predict_proba(X[cols])[:,1]
    m=xgb.XGBClassifier(n_estimators=n_fixed or 4000,subsample=.8,tree_method='hist',n_jobs=4,random_state=0,eval_metric='auc',early_stopping_rounds=None if n_fixed else 150,**k)
    if n_fixed:m.fit(Xn.loc[rows,cols],y[rows])
    else:m.fit(Xn.loc[tr,cols],y[tr],eval_set=[(Xn.loc[va,cols],y[va])],verbose=False)
    return m,(n_fixed or m.best_iteration+1),m.predict_proba(Xn[cols])[:,1]
res={}
for name,(kind,cols,k) in CAND.items():
    f=C8/f'{name}.json'
    if not f.exists():
        if time.time()-T0>BUDGET:print('PAUSE before',name);sys.exit(0)
        m,n,p=fit(kind,cols,k);np.save(C8/f'{name}.npy',p.astype('float32'));f.write_text(json.dumps(dict(trees=int(n),auc_valid=roc_auc_score(y[va],p[va]),auc_test=roc_auc_score(y[te],p[te]),seconds=round(time.time()-T0))))
    res[name]=json.loads(f.read_text());res[name]['p']=np.load(C8/f'{name}.npy');print(name,{k:(round(v,4) if isinstance(v,float) else v) for k,v in res[name].items() if k!='p'},flush=True)
# ---- blends on the logit scale (equal weights; nothing is fitted on the validation window)
lg=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
bl=max((n for n in res if n.startswith('lgbm_fe')),key=lambda n:res[n]['auc_valid']);bx=max((n for n in res if n.startswith('xgb')),key=lambda n:res[n]['auc_valid'])
pb=(lg(res[bl]['p'])+lg(res[bx]['p']))/2;res['blend_best_lgbm_xgb']=dict(trees=0,auc_valid=roc_auc_score(y[va],pb[va]),auc_test=roc_auc_score(y[te],pb[te]),p=pb,parts=[bl,bx])
win=max(res,key=lambda n:res[n]['auc_valid']);print('winner on validation:',win,flush=True)
if os.environ.get('CREDIT_FINAL','auto')=='blend':win='blend_best_lgbm_xgb';print('fixed by CREDIT_FINAL:',win,flush=True)
# ---- refit the winner on train + validation and score the test loans
f=C8/'final.json'
if not f.exists():
    if time.time()-T0>BUDGET:print('PAUSE before final refit');sys.exit(0)
    parts=res[win].get('parts',[win]);ps=[]
    for n in parts:
        kind,cols,k=CAND[n];_,_,p=fit(kind,cols,k,n_fixed=int(round(1.2*res[n]['trees'])),rows=tv);ps.append(lg(p))
    pf=np.mean(ps,axis=0);np.save(C8/'final.npy',pf.astype('float32'));f.write_text(json.dumps(dict(winner=win,parts=parts,auc_test=roc_auc_score(y[te],pf[te]))))
    # the step-03 model refitted the same way, so that the gain from more data and the gain from the new model can be told apart
    kind,cols,k=CAND['lgbm_step03'];_,_,p0=fit(kind,cols,k,n_fixed=int(round(1.2*res['lgbm_step03']['trees'])),rows=tv);np.save(C8/'step03_refit.npy',p0.astype('float32'))
fin=json.loads(f.read_text());pf=np.load(C8/'final.npy');p0=np.load(C8/'step03_refit.npy')
def ks(yv,p):
    o=np.argsort(-p);yv=yv[o];return float(np.max(np.abs(np.cumsum(yv)/yv.sum()-np.cumsum(1-yv)/(1-yv).sum())))
rows=[dict(model=n,trees=r['trees'],auc_valid=r['auc_valid'],auc_test=r['auc_test'],ks_test=ks(y[te],r['p'][te]),fitted_on='train',chosen=(n==win)) for n,r in res.items()]
rows.append(dict(model='step-03 LightGBM, refitted on train+valid',trees=np.nan,auc_valid=np.nan,auc_test=roc_auc_score(y[te],p0[te]),ks_test=ks(y[te],p0[te]),fitted_on='train+valid',chosen=False))
rows.append(dict(model=f'FINAL: {win}, refitted on train+valid',trees=np.nan,auc_valid=np.nan,auc_test=fin['auc_test'],ks_test=ks(y[te],pf[te]),fitted_on='train+valid',chosen=True))
out=pd.DataFrame(rows);out.to_csv(RES/'08_stronger_model.csv',index=False);pd.set_option('display.width',200);print(out.round(4).to_string())
# ---- same approval rate for both models: approve the loans whose PD is at or below the model's own 2015 quantile (an after-the-fact cut, for comparing models only)
fx=[];q=d[te];net=(q.total_pymnt-q.funded_amnt).to_numpy()
for a_ in (.9,.8,.7):
    for n,p in (('step-03 LightGBM',res['lgbm_step03']['p'][te]),('final blend' if len(fin['parts'])>1 else 'final model',pf[te])):
        k_=p<=np.quantile(p,a_);fx.append(dict(approve=a_,model=n,bad_rate=y[te][k_].mean(),profit_musd=round(float(pd.Series(net[k_]).sum())/1e6,5)))
fx=pd.DataFrame(fx);fx.to_csv(RES/'08_bad_rate_at_fixed_approval.csv',index=False);print(fx.round(4).to_string())
# is the difference on the test loans larger than sampling noise? bootstrap over loans, final model vs step-03 LightGBM (both as first fitted, and both refitted)
rng=np.random.default_rng(0);yt=y[te];a,b,c=res['lgbm_step03']['p'][te],pf[te],p0[te];dif=[];dif2=[]
for _ in range(200):
    i=rng.integers(0,len(yt),len(yt));dif.append(roc_auc_score(yt[i],b[i])-roc_auc_score(yt[i],a[i]));dif2.append(roc_auc_score(yt[i],b[i])-roc_auc_score(yt[i],c[i]))
bs=pd.DataFrame([dict(comparison='final vs step-03 LightGBM (trained on train only)',mean=np.mean(dif),lo95=np.quantile(dif,.025),hi95=np.quantile(dif,.975)),dict(comparison='final vs step-03 LightGBM refitted on the same rows',mean=np.mean(dif2),lo95=np.quantile(dif2,.025),hi95=np.quantile(dif2,.975))]);bs.to_csv(RES/'08_bootstrap_auc_gain.csv',index=False);print(bs.round(4).to_string())
d[['id']].assign(p_final=pf).to_parquet(WORK/'scores_final.parquet',index=False);print('DONE')
