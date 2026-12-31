"""Step 12: 决策层。同一批候选贷款、同一资金预算，比较四种选法。
月末批量选择：每个放款月是一个候选池，预算 = 当月申请总额 × 预算比例；各策略只能看到申请时信息 + 报价。
计划量用预期收益模型算，实际量用历史合同回放；两者分开报告。样本全部是平台批过的贷款，回放说明不了被拒客户。"""
import sys,time,json
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from decision_lib import *
T0=time.time();d=load_loans(['id','month','split','bad','int_rate','sub_grade','funded_amnt','total_pymnt','mob_last_pymnt']);d['funded_amnt']=d.funded_amnt.astype(float);d['int_rate']=d.int_rate.astype(float)
d=add_cash(d);p=pd.read_parquet(CACHE/'10_pd.parquet',columns=['id','seg','p_blind','p_aware','p_blend_raw']);d=d.merge(p,on='id',validate='1:1')
tr=d[d.seg=='train'];eco=EconModel().fit(tr);save(eco.table,'12_econ_parameters.csv');print(eco.table.round(4).to_string())
# ---- 现金流近似的误差：正常贷款按“合同余额走到最后还款月”推算利息，与实收净利息比较
g=tr[tr.bad==0];appr=g.funded_amnt*g.bal_years*g.int_rate/100;err=appr-g.net_hist
save(pd.DataFrame([dict(sample='训练期正常贷款',loans=len(g),actual_interest_musd=g.net_hist.sum()/1e6,approx_interest_musd=appr.sum()/1e6,total_error_pct=err.sum()/g.net_hist.sum(),median_abs_error_usd=err.abs().median(),corr=np.corrcoef(appr,g.net_hist)[0,1])]),'12_cashflow_approx_error.csv');print(pd.read_csv(OUT/'12_cashflow_approx_error.csv').round(4).to_string())
for k in ('blind','aware'):
    q=eco.parts(d['p_'+k],d.int_rate,d.funded_amnt);d['ev_'+k]=q.ev.to_numpy();d['el_'+k]=q.exp_loss.to_numpy()
# ---- 收益模型自身的校准：计划 vs 实际
rows=[]
for s in ('policy','test'):
    x=d[d.seg==s]
    for k in ('blind','aware'):
        rows.append(dict(segment=s,pd=k,group='全部',loans=len(x),planned_net_econ_musd=x['ev_'+k].sum()/1e6,actual_net_econ_musd=x.net_econ.sum()/1e6,planned_loss_rate=x['el_'+k].sum()/x.funded_amnt.sum(),actual_loss_rate=replay(x,np.ones(len(x),bool))['loss_rate']))
        for gr,z in x.groupby(x.sub_grade.str[0]):rows.append(dict(segment=s,pd=k,group=gr,loans=len(z),planned_net_econ_musd=z['ev_'+k].sum()/1e6,actual_net_econ_musd=z.net_econ.sum()/1e6,planned_loss_rate=z['el_'+k].sum()/z.funded_amnt.sum(),actual_loss_rate=replay(z,np.ones(len(z),bool))['loss_rate']))
print(save(pd.DataFrame(rows),'12_plan_vs_actual_by_grade.csv').round(4).to_string())
# ---- 损失率上限：在 2014Q4 上定，等于该季度全部候选的预期损失率 × 0.85；2015 年原样使用
po=d[d.seg=='policy'];te=d[d.seg=='test'];CAP={k:CFG['main_loss_cap_ratio']*po['el_'+k].sum()/po.funded_amnt.sum() for k in ('blind','aware')};SH=CFG['main_budget_share'];print('损失率上限',CAP)
def choose(x,strat,k,share,cap):
    a=x.funded_amnt.to_numpy();B=share*a.sum();ev=x['ev_'+k].to_numpy();el=x['el_'+k].to_numpy()
    if strat=='pd':return greedy_budget(-x['p_'+k].to_numpy(),a,B),None
    if strat=='ev_rate':return greedy_budget(ev/a,a,B,ev>0),None
    r=dual_select(ev,a,B,el,cap);return r['x'],r
def run(x,strat,k,share,cap,detail=None):
    keep=np.zeros(len(x),bool);pos=np.arange(len(x));mon=x.month.to_numpy();info=[]
    for m in np.unique(mon):
        i=pos[mon==m];s=x.iloc[i];sel,r=choose(s,strat,k,share,cap);keep[i]=sel;q=s[sel];A=q.funded_amnt.sum()
        info.append(dict(month=m,status=(r or {}).get('status','ok'),gap=(r or {}).get('gap',0.),shadow_price=(r['duals'][0] if r is not None and len(r['duals']) else np.nan),planned_net_econ_musd=q['ev_'+k].sum()/1e6,planned_loss_rate=safe_div(q['el_'+k].sum(),A),budget_musd=share*s.funded_amnt.sum()/1e6,**replay(s,sel)))
    return keep,pd.DataFrame(info)
STR=[('① 全部保留（平台实际做法，不受预算约束）',None,None),('② 按 PD 从低到高（不看价格的 PD）','pd','blind'),('②′ 按 PD 从低到高（看价格的 PD）','pd','aware'),('③ 单位资金预期净收益（不看价格的 PD）','ev_rate','blind'),('③′ 单位资金预期净收益（看价格的 PD）','ev_rate','aware'),
     ('④ 组合选择：预算+损失率上限（不看价格的 PD）','lp','blind'),('④′ 组合选择：预算+损失率上限（看价格的 PD）','lp','aware')]
def random_base(x,share):                       # 同预算随机放款的期望值：各项按比例缩放
    r=replay(x,np.ones(len(x),bool));return dict(r,loans=int(round(r['loans']*share)),approval_rate=share,funded_musd=r['funded_musd']*share,capital_share=share,net_hist_musd=r['net_hist_musd']*share,net_econ_musd=r['net_econ_musd']*share)
def table(x,share,label):
    rows=[dict(segment=label,strategy='⓪ 同预算随机放款（期望值）',**random_base(x,share))];keeps={};mons=[]
    for n,st,k in STR:
        if st is None:keep=np.ones(len(x),bool);rows.append(dict(segment=label,strategy=n,**replay(x,keep)));keeps[n]=keep;continue
        keep,info=run(x,st,k,share,CAP[k]);q=x[keep];keeps[n]=keep;mons.append(info.assign(strategy=n))
        rows.append(dict(segment=label,strategy=n,planned_net_econ_musd=q['ev_'+k].sum()/1e6,planned_loss_rate=q['el_'+k].sum()/q.funded_amnt.sum(),loss_cap=CAP[k] if st=='lp' else np.nan,max_gap=info.gap.max(),infeasible_months=int((info.status!='ok').sum()),**replay(x,keep)))
    return pd.DataFrame(rows),keeps,pd.concat(mons,ignore_index=True)
Tpo,_,_=table(po,SH,'2014Q4 策略选择段');Tte,K,MON=table(te,SH,'2015 历史回放');T=pd.concat([Tpo,Tte]);save(T,'12_strategy_comparison.csv');save(MON,'12_strategy_by_month.csv');pd.set_option('display.width',300);pd.set_option('display.max_columns',30)
print(T[['segment','strategy','loans','funded_musd','bad_rate','loss_rate','planned_loss_rate','loss_cap','planned_net_econ_musd','net_econ_musd','net_hist_musd','roi_econ','max_gap']].round(4).to_string());print('用时',round(time.time()-T0))
_c=Tpo[Tpo.strategy.str.contains('②|③|④')].sort_values('net_econ_musd',ascending=False);best=_c.strategy.iloc[0];print('2014Q4 上选出的主策略:',best);(OUT/'12_chosen.json').write_text(json.dumps(dict(main_strategy=best,rule='受预算约束的全部策略中，2014Q4 回放经济净收益最高',runner_up=_c.strategy.iloc[1],margin_musd=float(_c.net_econ_musd.iloc[0]-_c.net_econ_musd.iloc[1]),loss_cap=CAP,budget_share=SH),ensure_ascii=False,indent=1),encoding='utf-8')
# ---- 不确定性：相对“② 按 PD（不看价格）”的增量；放款月内对贷款做自助抽样，另做按月整块抽样
ref='② 按 PD 从低到高（不看价格的 PD）';rng=np.random.default_rng(CFG['seed']);v=te.net_econ.to_numpy()/1e6;vh=te.net_hist.to_numpy()/1e6;mon=te.month.to_numpy();U=np.unique(mon);midx=[np.flatnonzero(mon==u) for u in U];nb=CFG['bootstrap'] if not SMOKE else 50;rows=[];R0=random_base(te,SH)
for n,kp in K.items():
    if n.startswith(('①','⓪')) or n==ref:continue
    for nm,vv in (('net_econ',v),('net_hist',vh)):
        df=(kp.astype(float)-K[ref].astype(float))*vv;by=np.array([df[i].sum() for i in midx]);nz=df[df!=0]
        lo=np.array([rng.poisson(1.,len(nz))@nz for _ in range(nb)]);mb=np.array([by[rng.integers(0,len(U),len(U))].sum() for _ in range(2000)])
        rows.append(dict(strategy=n,reference=ref,metric=nm+'_musd',delta=df.sum(),loan_lo95=np.quantile(lo,.025),loan_hi95=np.quantile(lo,.975),month_lo95=np.quantile(mb,.025),month_hi95=np.quantile(mb,.975),months_better=int((by>0).sum()),months=len(U),decisions_different=int((kp!=K[ref]).sum())))
print(save(pd.DataFrame(rows),'12_uncertainty.csv').round(3).to_string())
# ---- 降低坏账率却减少总收益
cur=[]
for k in ('blind',):
    for s in np.arange(.3,1.001,.05):
        kp,_=run(te,'pd',k,s,None);cur.append(dict(budget_share=s,**replay(te,kp)))
C=save(pd.DataFrame(cur),'12_pd_ranking_curve.csv');print(C[['budget_share','bad_rate','net_econ_musd','net_hist_musd','roi_econ']].round(4).to_string())
# ---- 策略分歧：②批③′不批，和反过来
a,b=K[ref],K['③′ 单位资金预期净收益（看价格的 PD）'];rows=[]
for n,m in (('只有按PD会放',a&~b),('只有按预期收益会放',b&~a),('两者都放',a&b),('两者都不放',~a&~b)):
    z=te[m];rows.append(dict(group=n,**replay(te,m),mean_int_rate=z.int_rate.mean(),mean_pd=z.p_aware.mean(),mean_planned_roi=z.ev_aware.sum()/z.funded_amnt.sum(),top_grade=z.sub_grade.str[0].mode().iloc[0]))
print(save(pd.DataFrame(rows),'12_disagreement_groups.csv')[['group','loans','bad_rate','mean_int_rate','mean_pd','mean_planned_roi','roi_econ','net_econ_musd','top_grade']].round(4).to_string())
ex=pd.concat([te[a&~b].sample(3,random_state=1),te[b&~a].sample(3,random_state=1)]);ex['case']=['只有按PD会放']*3+['只有按预期收益会放']*3;save(ex[['case','id','month','sub_grade','int_rate','funded_amnt','p_blind','p_aware','ev_blind','ev_aware','bad','net_hist','net_econ']],'12_disagreement_cases.csv')
d[['id','month','seg','sub_grade','int_rate','funded_amnt','bad','net_hist','net_econ','bal_years','p_blind','p_aware','ev_blind','ev_aware','el_blind','el_aware']].assign(**{'keep_'+str(i):pd.Series(k,index=te.index) for i,k in enumerate(K.values())}).to_parquet(CACHE/'12_loans.parquet',index=False);print('用时',round(time.time()-T0))
