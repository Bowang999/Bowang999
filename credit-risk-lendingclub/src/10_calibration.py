"""Step 10: 从排序到可用的违约概率。
(1) 重新训练不占用校准段的“干净版”LightGBM 与融合模型：树的棵数在训练期内部按时间切分确定（2013-01..2014-02 拟合，2014-03..06 早停），
    然后用整个训练期重训；2014 年下半年完全没有参与拟合、早停或选参。超参数沿用 03/08 步已有的设置，不再搜索。
(2) 校准器只在 2014-07..09 拟合，在 2014-10..12 上选择；2015 年只评价一次。
第二个候选模型默认是融合（LightGBM+XGBoost）；CREDIT_SECOND=lgbm_fe_slow 时换成单个 LightGBM，用来检查第 08 步换了赢家以后结论变不变。
可断点续跑：每个模型的预测缓存在 work/decision_v1/。"""
import os,sys,time,json
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb,xgboost as xgb
from sklearn.metrics import roc_auc_score,brier_score_loss,log_loss
sys.path.insert(0,str(Path(__file__).resolve().parent))
from decision_lib import *
F=(WORK/'features.txt').read_text().split();T0=time.time()
d=load_loans(['id','month','split','bad','int_rate','sub_grade']+F+CATEGORICAL);X=add_fe(d,F);g=seg(d.month);y=d.bad.to_numpy();tr=(g=='train').to_numpy();inn=tr&(d.month<=CFG['inner_fit_end']).to_numpy();es=tr&~inn
BASE=F+CATEGORICAL;ALL=list(X);Xn=X.copy()
for c in CATEGORICAL:Xn[c]=X[c].cat.codes.astype('float32')
mc=(lambda v:v) if not SMOKE else (lambda v:max(20,v//20))
SPEC={'lgbm':('lgb',BASE,dict(learning_rate=.03,num_leaves=15,min_child_samples=mc(1000),colsample_bytree=.6,reg_lambda=10)),
      'lgbm_fe_slow':('lgb',ALL,dict(learning_rate=.015,num_leaves=15,min_child_samples=mc(1000),colsample_bytree=.4,reg_lambda=50)),
      'xgb_fe_depth4':('xgb',ALL,dict(learning_rate=.03,max_depth=4,min_child_weight=mc(200),colsample_bytree=.5,reg_lambda=20))}
SLOW=os.environ.get('CREDIT_SECOND','blend')=='lgbm_fe_slow';SN,SK=('LightGBM 慢学习率版（干净版）','slow_clean') if SLOW else ('融合（干净版）','blend_clean')
if SLOW:SPEC.pop('xgb_fe_depth4')
fj8=WORK/'08'/'final.json';FN='融合（08步，训练+验证重训）' if not fj8.exists() or len(json.loads(fj8.read_text())['parts'])>1 else 'LightGBM 慢学习率版（08步，训练+验证重训）'
def model(kind,k,n,stop):
    if kind=='lgb':return lgb.LGBMClassifier(n_estimators=n,subsample=.8,subsample_freq=1,random_state=CFG['seed'],n_jobs=4,verbose=-1,**k)
    return xgb.XGBClassifier(n_estimators=n,subsample=.8,tree_method='hist',n_jobs=4,random_state=CFG['seed'],eval_metric='auc',early_stopping_rounds=150 if stop else None,**k)
for name,(kind,cols,k) in SPEC.items():
    f=CACHE/f'10_{name}.npy';fj=CACHE/f'10_{name}.json'
    if f.exists():continue
    Z=X if kind=='lgb' else Xn;t=time.time()
    if not fj.exists():
        m=model(kind,k,3000,True)
        if kind=='lgb':m.fit(Z.loc[inn,cols],y[inn],eval_set=[(Z.loc[es,cols],y[es])],eval_metric='auc',callbacks=[lgb.early_stopping(150,verbose=False)]);n=m.best_iteration_
        else:m.fit(Z.loc[inn,cols],y[inn],eval_set=[(Z.loc[es,cols],y[es])],verbose=False);n=m.best_iteration+1
        fj.write_text(json.dumps(dict(trees_inner=int(n),trees_refit=int(round(n*tr.sum()/inn.sum())),auc_inner_es=float(roc_auc_score(y[es],m.predict_proba(Z.loc[es,cols])[:,1])),fit_rows=int(inn.sum()),refit_rows=int(tr.sum()))))
    n=json.loads(fj.read_text())['trees_refit'];m=model(kind,k,n,False);m.fit(Z.loc[tr,cols],y[tr]);p=m.predict_proba(Z[cols])[:,1];np.save(f,p.astype('float32'))
    if name=='lgbm':save_booster(m.booster_,CACHE/'10_lgbm.txt')
    print(name,fj.read_text(),round(time.time()-t),'s',flush=True)
    if time.time()-T0>float(sys.argv[1] if len(sys.argv)>1 else 1e9):print('PAUSE：重新运行本步继续');sys.exit(3)
P={k:np.load(CACHE/f'10_{k}.npy').astype(float) for k in SPEC}
old=d[['id']].merge(pd.read_parquet(WORK/'scores.parquet',columns=['id','p_scorecard','p_lgbm']),on='id',how='left',validate='1:1').merge(pd.read_parquet(WORK/'scores_final.parquet'),on='id',how='left',validate='1:1')
M={'评分卡（03步，训练期拟合）':('train','验证期只用来选 C 和 IV 规则',old.p_scorecard.to_numpy(float)),'LightGBM（03步原版）':('train','验证期用于早停和选参',old.p_lgbm.to_numpy(float)),
   'LightGBM（干净版）':('train','未使用 2014H2',P['lgbm']),SN:('train','未使用 2014H2',P['lgbm_fe_slow'] if SLOW else expit((logit(P['lgbm_fe_slow'])+logit(P['xgb_fe_depth4']))/2)),
   FN:('train+valid','2014H2 参与拟合，不能用来校准',expit(old.p_final.to_numpy(float)))}
if not SMOKE:                                  # 03 步原版 LightGBM 用训练+验证重训（08 步缓存），用来拆分“多半年数据”和“换模型”
    a=pd.read_parquet(WORK/'model_data.parquet',columns=['id','split'],filters=[('split','in',['train','valid','test'])]).id.reset_index(drop=True);z=pd.Series(np.load(WORK/'08'/'step03_refit.npy'),index=a)
    chk=pd.Series(np.load(WORK/'08'/'final.npy'),index=a);assert np.allclose(chk.loc[d.id].to_numpy(),old.p_final.to_numpy()),'08 步缓存的行序与 id 不对应'
    M['LightGBM（03步规格，训练+验证重训）']=('train+valid','2014H2 参与拟合，不能用来校准',z.loc[d.id].to_numpy(float))
te=(g=='test').to_numpy();ca=(g=='calib').to_numpy();po=(g=='policy').to_numpy()
rows=[dict(model=n,fitted_on=fo,note=nt,auc_2015=roc_auc_score(y[te],p[te]),ks_2015=ks(y[te],p[te]),brier_2015=brier_score_loss(y[te],p[te]),logloss_2015=log_loss(y[te],p[te]),ece_2015=ece(y[te],p[te]),mean_pred=p[te].mean(),bad_rate=y[te].mean(),auc_policy_2014Q4=roc_auc_score(y[po],p[po]) if fo=='train' else np.nan) for n,(fo,nt,p) in M.items()]
R=save(pd.DataFrame(rows),'10_model_comparison.csv');pd.set_option('display.width',250);print(R.drop(columns=['note']).round(4).to_string())
if not SMOKE:
    q=R.set_index('model');A=lambda m,c:q.loc[m,c];r=[]
    for c in ('auc_2015','ks_2015','brier_2015'):
        r+=[dict(metric=c,step='只加半年数据（LightGBM，03步规格）',delta=A('LightGBM（03步规格，训练+验证重训）',c)-A('LightGBM（03步原版）',c)),dict(metric=c,step='只换模型（都用训练+验证）',delta=A(FN,c)-A('LightGBM（03步规格，训练+验证重训）',c)),
            dict(metric=c,step='只换模型（都只用训练期，干净版）',delta=A(SN,c)-A('LightGBM（干净版）',c)),dict(metric=c,step='合计',delta=A(FN,c)-A('LightGBM（03步原版）',c))]
    print(save(pd.DataFrame(r),'10_gain_decomposition.csv').round(5).to_string())
# ---- 校准
rate=d.int_rate.to_numpy(float);rows=[];keep={}
for base,p in (('scorecard',M['评分卡（03步，训练期拟合）'][2]),('lgbm_clean',P['lgbm']),(SK,M[SN][2])):
    for kind in ('none','platt','isotonic','platt_price'):
        q=Calibrator(kind).fit(p[ca],y[ca],rate[ca]).predict(p,rate);keep[f'{base}|{kind}']=q
        for sname,m in (('policy_2014Q4',po),('test_2015',te)):
            rows.append(dict(model=base,calibration=kind,segment=sname,auc=roc_auc_score(y[m],q[m]),ks=ks(y[m],q[m]),brier=brier_score_loss(y[m],q[m]),logloss=log_loss(y[m],np.clip(q[m],1e-6,1-1e-6)),ece=ece(y[m],q[m]),mean_pred=q[m].mean(),actual=y[m].mean(),share_pd_gt_20pct=float((q[m]>.2).mean())))
K=save(pd.DataFrame(rows),'10_calibration_methods.csv');print(K.round(4).to_string())
s=K[K.segment=='policy_2014Q4'];blind=s[s.calibration!='platt_price'].sort_values('logloss').iloc[0];aware=s[s.calibration=='platt_price'].sort_values('logloss').iloc[0]
ch=dict(selection='2014Q4 对数损失最小',price_blind=f'{blind.model}|{blind.calibration}',price_aware=f'{aware.model}|{aware.calibration}');(OUT/'10_chosen.json').write_text(json.dumps(ch,ensure_ascii=False,indent=1),encoding='utf-8');print(ch)
o=d[['id','month','split','bad','int_rate','sub_grade']].copy();o['seg']=g
for k,v in dict(p_scorecard=keep['scorecard|none'],p_lgbm_raw=keep['lgbm_clean|none'],p_blend_raw=keep[SK+'|none'],p_blind=keep[ch['price_blind']],p_aware=keep[ch['price_aware']]).items():o[k]=v
o.to_parquet(CACHE/'10_pd.parquet',index=False)
# ---- 分十档、分季度、按利率分档的校准情况（2015）
rows=[];o['q']=pd.PeriodIndex(o.month,freq='M').asfreq('Q').astype(str)
for n in ('p_scorecard','p_lgbm_raw','p_blend_raw','p_blind','p_aware'):
    x=o[te];dec=pd.qcut(x[n].rank(method='first'),10,labels=False)
    for k,z in x.groupby(dec):rows.append(dict(score=n,view='decile',group=str(int(k)+1),loans=len(z),predicted=z[n].mean(),actual=z.bad.mean()))
    for k,z in o[o.seg!='train'].groupby('q'):rows.append(dict(score=n,view='quarter',group=k,loans=len(z),predicted=z[n].mean(),actual=z.bad.mean()))
    for k,z in x.groupby(x.sub_grade.str[0]):rows.append(dict(score=n,view='grade',group=k,loans=len(z),predicted=z[n].mean(),actual=z.bad.mean()))
V=save(pd.DataFrame(rows),'10_calibration_views.csv');print(V[(V['view']!='decile')&V.score.isin(['p_blind','p_aware'])].pivot(index=['view','group'],columns='score',values='predicted').join(V[V.score=='p_blind'].set_index(['view','group']).actual).round(4).to_string())
# ---- 排序几乎不变、概率变了：对“PD≤20% 才批”这类绝对门槛的影响
raw=o[te].p_blend_raw if SK in ch['price_blind'] else o[te].p_lgbm_raw if 'lgbm' in ch['price_blind'] else o[te].p_scorecard;b=o[te].p_blind;yt=o[te].bad;E=[]
for t in (.10,.15,.20,.25,.30):
    a0=raw<=t;a1=b<=t;E.append(dict(threshold=t,approve_uncalibrated=a0.mean(),approve_calibrated=a1.mean(),decisions_changed=(a0!=a1).mean(),bad_rate_uncal=yt[a0].mean(),bad_rate_cal=yt[a1].mean(),bad_rate_of_newly_declined=yt[a0&~a1].mean() if (a0&~a1).any() else np.nan))
print(save(pd.DataFrame(E),'10_threshold_effect.csv').round(4).to_string());print('排序相关 (Spearman) 未校准 vs 校准后:',round(raw.corr(b,method='spearman'),6))
# ---- 风险驱动因素：LightGBM 干净版的 TreeSHAP（pred_contrib，对数几率单位）
bst=load_booster(CACHE/'10_lgbm.txt');ix=np.flatnonzero(te);rng=np.random.default_rng(CFG['seed']);sm=np.sort(rng.choice(ix,min(20000,len(ix)),replace=False));S=bst.predict(X.loc[sm,BASE],pred_contrib=True)
imp=pd.DataFrame(dict(feature=BASE,mean_abs_shap=np.abs(S[:,:-1]).mean(0),corr_value_shap=[np.nan if c in CATEGORICAL else pd.Series(X.loc[sm,c].to_numpy(float)).corr(pd.Series(S[:,i]),method='spearman') for i,c in enumerate(BASE)])).sort_values('mean_abs_shap',ascending=False);save(imp,'10_shap_global.csv');print(imp.head(10).round(3).to_string())
hi=int(np.argmax(S.sum(1)));lo=int(np.argmin(S.sum(1)));L=[]
for tag,i in (('高风险样例',hi),('低风险样例',lo)):
    for jx in np.argsort(-np.abs(S[i,:-1]))[:8]:L.append(dict(case=tag,feature=BASE[jx],value=str(X.loc[sm[i],BASE[jx]]),shap_logit=S[i,jx],base_logit=S[i,-1],pd_raw=float(expit(S[i].sum())),actual_bad=int(y[sm[i]])))
save(pd.DataFrame(L),'10_shap_cases.csv');print('用时',round(time.time()-T0))
