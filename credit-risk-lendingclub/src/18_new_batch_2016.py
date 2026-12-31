"""Step 18: 补充检验——2016 年 1–2 月新批次的放款回放。规则见 docs/补充检验方案.md。
不训练新模型：把正式融合模型按记录原样重建，过了三道核对才看新批次。结果写到 results/extra_2016/，只算一次。
  python 18_new_batch_2016.py rehearse   用 2015-01/02 冒充新批次排练，写到 work/extra_2016/rehearsal
  python 18_new_batch_2016.py lock       锁定方案、代码和输入
  python 18_new_batch_2016.py run        正式计算（没有锁定、内容变过、已有结果，都会拒绝）"""
import datetime,hashlib,json,sys
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb,xgboost as xgb
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parent))
from decision_lib import *
MODE=sys.argv[1] if len(sys.argv)>1 else 'run';assert MODE in ('rehearse','lock','run') and not SMOKE
NEW=RES/'extra_2016';TMP=WORK/'extra_2016';TMP.mkdir(exist_ok=True);LOCK=NEW/'LOCK.json';NB,SEED18=10000,20261231
DEP=[ROOT/'docs'/'补充检验方案.md',Path(__file__).resolve(),ROOT/'src'/'decision_lib.py',ROOT/'configs'/'decision.json',WORK/'model_data.parquet',OUT/'12_econ_parameters.csv',OUT/'12_strategy_comparison.csv']+[CACHE/f'10_{n}.{e}' for n in ('lgbm_fe_slow','xgb_fe_depth4') for e in ('npy','json')]
def digest():return {f.name:hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n') if f.suffix in('.md','.py') else f.read_bytes()).hexdigest() for f in DEP}
if MODE=='lock':
    assert not LOCK.exists(),'已经锁定过';NEW.mkdir(parents=True,exist_ok=True)
    LOCK.write_text(json.dumps(dict(locked_at_utc=datetime.datetime.utcnow().isoformat(timespec='seconds'),sha256=digest()),ensure_ascii=False,indent=1),encoding='utf-8');print('已锁定',LOCK.read_text(encoding='utf-8'));sys.exit()
if MODE=='run':
    assert LOCK.exists(),'先锁定';ch=[k for k,v in json.loads(LOCK.read_text(encoding='utf-8'))['sha256'].items() if digest()[k]!=v];assert not ch,f'锁定后变过：{ch}'
    assert not list(NEW.glob('18_*')),'已有正式结果，只算一次'
DST=NEW if MODE=='run' else TMP/'rehearsal';DST.mkdir(parents=True,exist_ok=True)
put=lambda df,n:(df.to_csv(DST/n,index=False,encoding='utf-8-sig'),df)[1]
# ------------------------------------------------------------------ 重建正式模型
F=(WORK/'features.txt').read_text().split();COLS=['id','month','split','bad','int_rate','sub_grade','funded_amnt','total_pymnt','mob_last_pymnt','loan_status']+F+CATEGORICAL
d=load_loans(list(dict.fromkeys(COLS)));g=seg(d.month);tr=(g=='train').to_numpy();ca=(g=='calib').to_numpy();y=d.bad.to_numpy()
if MODE=='run':b=load_loans(list(dict.fromkeys(COLS)),('monitor',));b=b[b.month.isin(['2016-01','2016-02'])].reset_index(drop=True);assert len(b)==50637
else:
    b=d[d.month.isin(['2015-01','2015-02'])].reset_index(drop=True).copy();r=np.random.default_rng(1);i=r.choice(len(b),500,replace=False);b['loan_status']=b.loan_status.astype(str);b.loc[i,'bad']=np.nan;b.loc[i,'loan_status']='Current'
def feats(z):
    X=add_fe(z,F);Xn=X.copy()
    for c in CATEGORICAL:Xn[c]=X[c].cat.codes.astype('float32')
    return X,Xn
X,Xn=feats(d);Bx,Bn=feats(b);ALL=list(X);raw={}
def cached(n,make):                                  # 重建一次约 1–2 分钟，存下来便于中断后接着做
    f,fb=TMP/f'{n}_old.npy',TMP/f'{n}_{MODE}.npy'
    if not (f.exists() and fb.exists()):
        p,q=make();np.save(f,p.astype('float32'));np.save(fb,q.astype('float32'))
    return np.load(f),np.load(fb)
def make_lgb():
    f=TMP/'lgbm_fe_slow.txt';n=json.loads((CACHE/'10_lgbm_fe_slow.json').read_text())['trees_refit']
    if not f.exists():
        m=lgb.LGBMClassifier(n_estimators=n,subsample=.8,subsample_freq=1,random_state=CFG['seed'],n_jobs=4,verbose=-1,learning_rate=.015,num_leaves=15,min_child_samples=1000,colsample_bytree=.4,reg_lambda=50);m.fit(X.loc[tr,ALL],y[tr]);save_booster(m.booster_,f)
    m=load_booster(f);return m.predict(X[ALL]),m.predict(Bx[ALL])
def make_xgb():
    f=TMP/'xgb_fe_depth4.ubj';n=json.loads((CACHE/'10_xgb_fe_depth4.json').read_text())['trees_refit'];m=xgb.XGBClassifier(n_estimators=n,subsample=.8,tree_method='hist',n_jobs=4,random_state=CFG['seed'],eval_metric='auc',learning_rate=.03,max_depth=4,min_child_weight=200,colsample_bytree=.5,reg_lambda=20)
    if f.exists():m.load_model(bytearray(f.read_bytes()))
    else:m.fit(Xn.loc[tr,ALL],y[tr]);f.write_bytes(bytes(m.get_booster().save_raw('ubj')))
    return m.predict_proba(Xn[ALL])[:,1],m.predict_proba(Bn[ALL])[:,1]
chk=[]
for n,mk in (('lgbm_fe_slow',make_lgb),('xgb_fe_depth4',make_xgb)):
    p,q=cached(n,mk);old=np.load(CACHE/f'10_{n}.npy');df=float(np.abs(p-old).max());chk.append(dict(check=f'重建 {n} 与旧预测逐位相同',rows=len(p),max_abs_diff=df,passed=bool(np.array_equal(p,old))));raw[n]=(p.astype(float),q.astype(float))
print(pd.DataFrame(chk).to_string(),flush=True);assert all(c['passed'] for c in chk),'第一道关没过，停止'
mix=lambda k:expit((logit(raw['lgbm_fe_slow'][k])+logit(raw['xgb_fe_depth4'][k]))/2);p0,pb=mix(0),mix(1);rate=d.int_rate.to_numpy(float)
cb,cw=Calibrator('platt').fit(p0[ca],y[ca],rate[ca]),Calibrator('platt_price').fit(p0[ca],y[ca],rate[ca])
def prep(z,p):
    z=z.copy();z['funded_amnt']=z.funded_amnt.astype(float);z['int_rate']=z.int_rate.astype(float);z['p_raw']=p;z['p_blind']=cb.predict(p,z.int_rate);z['p_aware']=cw.predict(p,z.int_rate);return z
d=prep(d,p0);b=prep(b,pb);o=pd.read_parquet(CACHE/'10_pd.parquet',columns=['id','p_blind','p_aware']).set_index('id').loc[d.id]
for k in ('p_blind','p_aware'):v=float(np.abs(o[k].to_numpy()-d[k].to_numpy()).max());chk.append(dict(check=f'校准后概率 {k}',rows=len(d),max_abs_diff=v,passed=v<1e-9))
d=add_cash(d);eco=EconModel().fit(d[tr]);t=pd.read_csv(OUT/'12_econ_parameters.csv');v=max(float((t[c]-eco.table[c]).abs().max()) for c in ('good_ratio','lgd_net','by_good','by_bad'));chk.append(dict(check='收益参数',rows=len(t),max_abs_diff=v,passed=v<1e-9))
# ------------------------------------------------------------------ 选贷款（与第 12 步相同：每月一个池子，预算 = 当月申请总额 × 80%）
SH=CFG['main_budget_share'];N1,N2,N3,N0='② 按 PD 从低到高','③′ 单位资金预期净收益','① 全部保留（不受预算约束）','⓪ 同预算随机放款（期望值）'
def ev(z):z=z.copy();z['ev']=eco.parts(z.p_aware,z.int_rate,z.funded_amnt).ev.to_numpy();return z
def pick(z):
    k1,k2=np.zeros(len(z),bool),np.zeros(len(z),bool);mon=z.month.to_numpy()
    for m in np.unique(mon):
        i=np.flatnonzero(mon==m);a=z.funded_amnt.to_numpy()[i];B=SH*a.sum();e=z.ev.to_numpy()[i];k1[i]=greedy_budget(-z.p_blind.to_numpy()[i],a,B);k2[i]=greedy_budget(e/a,a,B,e>0)
    return k1,k2
x=ev(d[g=='test']);k1,k2=pick(x);s=pd.read_csv(OUT/'12_strategy_comparison.csv');s=s[s.segment.str.contains('2015')]
for nm,k,key in ((N1,k1,'② '),(N2,k2,'③′ ')):
    v=abs(replay(x,k)['net_econ_musd']-float(s[s.strategy.str.startswith(key)].net_econ_musd.iloc[0]));chk.append(dict(check=f'2015 年回放 {nm}',rows=int(k.sum()),max_abs_diff=v,passed=v<1e-6))
C=put(pd.DataFrame(chk),'18_gates.csv');print(C.to_string(),flush=True);assert C.passed.all(),'核对没过，停止，不看新批次'
# ------------------------------------------------------------------ 新批次
un=b.bad.isna().to_numpy();best,worst=b.copy(),b.copy();full=annuity(b.funded_amnt,b.int_rate)*TERM_M
best.loc[un,'bad']=0.;best.loc[un,'total_pymnt']=np.maximum(full,b.total_pymnt.astype(float))[un];best.loc[un,'mob_last_pymnt']=float(TERM_M);worst.loc[un,'bad']=1.
def compare(z1,z2,k1,k2):
    """②减③′。z1/z2：②、③′ 各自使用的结果表（只有极端情形两者不同）。"""
    a=k1*z1.net_econ.to_numpy()/1e6-k2*z2.net_econ.to_numpy()/1e6;q=a[k1!=k2];r=np.random.default_rng(SEED18);bs=np.concatenate([r.poisson(1.,(100,len(q)))@q for _ in range(NB//100)])
    return dict(pd_minus_return_musd=float(a.sum()),lo95=float(np.quantile(bs,.025)),hi95=float(np.quantile(bs,.975)),decisions_different=int((k1!=k2).sum()))
def rows(z,k1,k2,lab):
    al=replay(z,np.ones(len(z),bool));R=[dict(case=lab,strategy=N0,**dict(al,loans=int(round(al['loans']*SH)),approval_rate=SH,funded_musd=al['funded_musd']*SH,capital_share=SH,net_hist_musd=al['net_hist_musd']*SH,net_econ_musd=al['net_econ_musd']*SH)),dict(case=lab,strategy=N3,planned_net_econ_musd=z.ev.sum()/1e6,**al)]
    return R+[dict(case=lab,strategy=n,planned_net_econ_musd=z.ev[k].sum()/1e6,**replay(z,k)) for n,k in ((N1,k1),(N2,k2))]
A,D=[],[];z=ev(add_cash(b[~un]));k1,k2=pick(z);main='主口径（只含已有结果的贷款）';A+=rows(z,k1,k2,main);D.append(dict(case=main,**compare(z,z,k1,k2)))
for m in sorted(z.month.unique()):i=(z.month==m).to_numpy();D.append(dict(case=f'主口径，只看 {m}',**compare(z[i],z[i],k1[i],k2[i])))
B1,W1=ev(add_cash(best)),ev(add_cash(worst));k1,k2=pick(B1);assert all(np.array_equal(u,v) for u,v in zip((k1,k2),pick(W1)))
for lab,z_ in (('全部最好',B1),('全部最坏',W1)):A+=rows(z_,k1,k2,lab);D.append(dict(case=lab,**compare(z_,z_,k1,k2)))
D.append(dict(case='对②最有利的极端',**compare(B1,W1,k1&~k2,k2&~k1)));D.append(dict(case='对②最不利的极端',**compare(W1,B1,k1&~k2,k2&~k1)))
q=D[0];sg=lambda r:0 if r['lo95']<=0<=r['hi95'] else int(np.sign(r['pd_minus_return_musd']));w={r['case']:sg(r) for r in D}
verdict='看不出差别' if sg(q)==0 else ('②更好' if sg(q)>0 else '③′更好')+('' if w['全部最好']==w['全部最坏']==sg(q) else '，但会受没出结果的贷款影响')
put(pd.DataFrame(A),'18_strategies.csv');put(pd.DataFrame(D),'18_comparison.csv');Y=z.bad.to_numpy();T=x.bad.to_numpy();rk=[]
for n,u,t_ in (('2015 年',x,T),('2016 年 1–2 月（已有结果）',z,Y)):
    for c in ('p_raw','p_blind','p_aware'):rk.append(dict(sample=n,score=c,loans=len(u),auc=roc_auc_score(t_,u[c]),ks=ks(t_,u[c]),mean_pred=u[c].mean(),actual=t_.mean()))
put(pd.DataFrame(rk),'18_ranking.csv');gr=[]
for k,u in z.groupby(z.sub_grade.astype(str).str[0]):gr.append(dict(grade=k,loans=len(u),planned_net_econ_musd=u.ev.sum()/1e6,actual_net_econ_musd=u.net_econ.sum()/1e6,mean_pd=u.p_aware.mean(),bad_rate=u.bad.mean(),mean_int_rate=u.int_rate.mean()))
put(pd.DataFrame(gr),'18_plan_vs_actual_by_grade.csv')
(DST/'18_verdict.json').write_text(json.dumps(dict(verdict=verdict,main=q,status_counts=b.loan_status.astype(str).value_counts().to_dict(),computed_at_utc=datetime.datetime.utcnow().isoformat(timespec='seconds'),xgboost=xgb.__version__,lightgbm=lgb.__version__),ensure_ascii=False,indent=1),encoding='utf-8')
pd.set_option('display.width',250);print(pd.DataFrame(A)[['case','strategy','loans','bad_rate','planned_net_econ_musd','net_econ_musd']].round(4).to_string());print(pd.DataFrame(D).round(4).to_string());print(pd.DataFrame(rk).round(4).to_string());print('结论：',verdict)
