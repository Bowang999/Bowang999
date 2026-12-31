"""Step 03: application scorecard (WOE + logistic regression) and LightGBM, trained on 2013-01..2014-06,
tuned on 2014-07..12 and evaluated once on 2015 (out of time). Benchmarks: FICO alone and the lender's own sub-grade."""
import sys,json,warnings
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss
import lightgbm as lgb
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import *
warnings.filterwarnings('ignore')
d=pd.read_parquet(WORK/'model_data.parquet');F=(WORK/'features.txt').read_text().split()
tr,va,te=(d[d.split==s] for s in ('train','valid','test'));y=lambda x:x.bad.to_numpy()
def ks(yv,p):
    o=np.argsort(-p);yv=yv[o];b=np.cumsum(yv)/yv.sum();g=np.cumsum(1-yv)/(1-yv).sum();return float(np.max(np.abs(b-g)))
def metrics(name,p):
    r=dict(model=name)
    for s,x in (('valid',va),('test',te)):
        q=p[x.index];r[f'auc_{s}']=roc_auc_score(y(x),q);r[f'ks_{s}']=ks(y(x),q)
    return r
# ---------------------------------------------------------------- 1. WOE binning on the training window only
def edges(x,yv):
    m=x.notna()
    t=DecisionTreeClassifier(max_leaf_nodes=6,min_samples_leaf=int(.05*len(x)),random_state=0).fit(x[m].to_numpy().reshape(-1,1),yv[m])
    return np.sort(t.tree_.threshold[t.tree_.feature>=0])
def to_bin(x,e):return pd.Series(np.where(x.isna(),-1,np.searchsorted(e,x.fillna(0).to_numpy(),side='right')),index=x.index)
B=tr.bad.sum();G=len(tr)-B;bins={};tab=[]
def woe_table(f,b,labels):
    g=pd.DataFrame({'b':b,'y':tr.bad}).groupby('b').y.agg(['size','sum']);g['good']=g['size']-g['sum']
    g['woe']=np.log(((g['sum']+.5)/B)/((g['good']+.5)/G));g['iv']=((g['sum']/B)-(g['good']/G))*g.woe      # woe > 0 means riskier than average
    for k,r in g.iterrows():tab.append(dict(feature=f,bin=labels(k),n=int(r['size']),share=r['size']/len(tr),bad_rate=r['sum']/r['size'],woe=r.woe))
    return g.woe.to_dict(),g.iv.sum()
iv={}
for f in F:
    e=edges(tr[f],y(tr));lab=lambda k,e=e:'missing' if k==-1 else f"({'-inf' if k==0 else round(float(e[k-1]),4)}, {'inf' if k==len(e) else round(float(e[k]),4)}]"
    w,iv[f]=woe_table(f,to_bin(tr[f],e),lab);bins[f]=('num',e,w)
for f in CATEGORICAL:
    c=tr[f].fillna('missing').astype(str);big=c.value_counts(normalize=True);big=set(big[big>=.02].index)
    w,iv[f]=woe_table(f,c.where(c.isin(big),'other'),str);bins[f]=('cat',big,w)
def woe(x,feats=None):
    out={}
    for f in (feats or list(bins)):
        kind,e,w=bins[f]
        b=to_bin(x[f],e) if kind=='num' else x[f].fillna('missing').astype(str).where(lambda c:c.isin(e),'other')
        out[f]=b.map(w).fillna(0.).to_numpy(dtype='float32')
    return pd.DataFrame(out,index=x.index)
W=woe(tr);ivs=pd.Series(iv).sort_values(ascending=False);pd.DataFrame(tab).to_csv(RES/'03_woe_bins.csv',index=False)
# ---------------------------------------------------------------- 2. selection: IV >= 0.02, then drop the weaker of any pair with |corr| > 0.7
cand=[f for f in ivs.index if ivs[f]>=.02];C=W[cand].corr().abs();sel=[]
for f in cand:
    if all(C.loc[f,g]<=.7 for g in sel):sel.append(f)
Wv=woe(va)
def fit_lr(cols,c):return LogisticRegression(C=c,max_iter=500).fit(W[cols],y(tr))
best=None
for c in (.01,.1,1.):
    cols=list(sel)
    while True:                                                    # every WOE coefficient must be positive, otherwise the scorecard cannot be read
        m=fit_lr(cols,c);neg=[f for f,b in zip(cols,m.coef_[0]) if b<=0]
        if not neg:break
        cols=[f for f in cols if f!=neg[int(np.argmin([m.coef_[0][cols.index(f)] for f in neg]))]]
    a=roc_auc_score(y(va),m.predict_proba(Wv[cols])[:,1])
    if best is None or a>best[0]:best=(a,c,cols,m)
_,c_lr,cols,m=best;del W,Wv;W=woe(d,cols);p_lr=pd.Series(m.predict_proba(W[cols])[:,1],index=d.index)
factor=20/np.log(2);offset=600-factor*np.log(20)                 # 600 points at good:bad odds of 20:1, 20 points double the odds
points=pd.Series(offset-factor*(m.intercept_[0]+W[cols].to_numpy()@m.coef_[0]),index=d.index)
card=pd.DataFrame(tab);card=card[card.feature.isin(cols)].copy();card['coef']=card.feature.map(dict(zip(cols,m.coef_[0])));card['points']=(-factor*card.coef*card.woe).round(1)
card['iv']=card.feature.map(ivs);card.sort_values(['iv','feature'],ascending=[False,True]).to_csv(RES/'03_scorecard.csv',index=False)
pd.DataFrame({'feature':ivs.index,'iv':ivs.values,'passed_iv':[f in cand for f in ivs.index],'after_corr_filter':[f in sel for f in ivs.index],'in_scorecard':[f in cols for f in ivs.index]}).to_csv(RES/'03_iv.csv',index=False)
# ---------------------------------------------------------------- 3. LightGBM on raw features, tuned on the validation window
X=d[F].astype('float32')
for f in CATEGORICAL:X[f]=d[f].astype('category')
grid=[dict(num_leaves=n,min_child_samples=mc) for n in (7,15,31) for mc in (200,1000)];log=[];bestg=None
for g in grid:
    mdl=lgb.LGBMClassifier(n_estimators=2000,learning_rate=.03,subsample=.8,subsample_freq=1,colsample_bytree=.6,reg_lambda=10,random_state=0,n_jobs=4,verbose=-1,**g)
    mdl.fit(X.loc[tr.index],y(tr),eval_set=[(X.loc[va.index],y(va))],eval_metric='auc',callbacks=[lgb.early_stopping(100,verbose=False)])
    a=roc_auc_score(y(va),mdl.predict_proba(X.loc[va.index])[:,1]);log.append(dict(**g,trees=mdl.best_iteration_,auc_valid=a));print(log[-1],flush=True)
    if bestg is None or a>bestg[0]:bestg=(a,mdl)
gbm=bestg[1];p_gb=pd.Series(np.concatenate([gbm.predict_proba(X.iloc[i:i+200000])[:,1] for i in range(0,len(X),200000)]),index=d.index);del X;pd.DataFrame(log).to_csv(RES/'03_lgbm_grid.csv',index=False)
imp=pd.DataFrame({'feature':gbm.feature_name_,'gain':gbm.booster_.feature_importance('gain')}).sort_values('gain',ascending=False);imp['share']=imp.gain/imp.gain.sum();imp.to_csv(RES/'03_lgbm_importance.csv',index=False)
# ---------------------------------------------------------------- 4. evaluation
sub=pd.Series(pd.Categorical(d.sub_grade,categories=sorted(d.sub_grade.dropna().unique()),ordered=True).codes.astype(float),index=d.index)
rows=[metrics('FICO only',-d.fico),metrics('Lender sub-grade',sub),metrics(f'Scorecard ({len(cols)} variables)',p_lr),metrics('LightGBM',p_gb)]
for r,p in zip(rows[2:],(p_lr,p_gb)):
    r['brier_test']=brier_score_loss(y(te),p[te.index]);r['mean_pred_test']=p[te.index].mean();r['bad_rate_test']=te.bad.mean()
perf=pd.DataFrame(rows);perf.to_csv(RES/'03_performance.csv',index=False);print(perf.round(4).to_string())
q=[]
for s,x in (('train',tr),('valid',va),('test',te)):
    for mth,g in x.groupby(pd.PeriodIndex(x.month,freq='M').asfreq('Q').astype(str)):
        q.append(dict(split=s,quarter=mth,loans=len(g),bad_rate=g.bad.mean(),auc_scorecard=roc_auc_score(g.bad,p_lr[g.index]),auc_lgbm=roc_auc_score(g.bad,p_gb[g.index]),ks_scorecard=ks(g.bad.to_numpy(),p_lr[g.index].to_numpy()),ks_lgbm=ks(g.bad.to_numpy(),p_gb[g.index].to_numpy()),mean_pred_scorecard=p_lr[g.index].mean(),mean_pred_lgbm=p_gb[g.index].mean()))
pd.DataFrame(q).to_csv(RES/'03_by_quarter.csv',index=False)
cal=[]
for name,p in (('scorecard',p_lr),('lgbm',p_gb)):
    dec=pd.qcut(p[te.index],10,labels=False,duplicates='drop')
    for k,g in te.groupby(dec):cal.append(dict(model=name,decile=int(k)+1,loans=len(g),predicted=p[g.index].mean(),actual=g.bad.mean()))
pd.DataFrame(cal).to_csv(RES/'03_calibration_test.csv',index=False)
out=d[['id','month','split','bad','early_bad','fico','sub_grade','int_rate','funded_amnt','total_pymnt','loan_amnt']].copy();out['p_scorecard']=p_lr;out['points']=points;out['p_lgbm']=p_gb
out.to_parquet(WORK/'scores.parquet',index=False);W[cols].assign(id=d.id).to_parquet(WORK/'woe_selected.parquet',index=False)
json.dump(dict(scorecard_C=c_lr,scorecard_vars=cols,lgbm=bestg[1].get_params()|{'best_iteration':int(gbm.best_iteration_)}),open(RES/'03_chosen.json','w'),indent=1,default=str)
print('scorecard variables:',cols)
