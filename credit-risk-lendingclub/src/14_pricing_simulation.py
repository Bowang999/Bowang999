"""Step 14: 定价与额度的情景模拟。全部是假设下的计算，不使用任何新报价的“实际结果”——历史数据里没有。
对象：2014Q4 候选贷款（策略选择段）。原报价 r0、金额 A0；新报价 r0+Δ、A0×m。三组假设都写在表里：
  接受率   = expit(logit(a0) - κΔ)，a0=0.95；Δ 单位为百分点
  违约概率 = expit(logit(PD) + β_r Δ + β_a ln m)
  每个申请的预期净收益 = 接受率 × E[净收益 | 新报价]；提前还款比例、违约净损失沿用原利率档的训练期估计。"""
import sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from decision_lib import *
d=pd.read_parquet(CACHE/'12_loans.parquet');po=d[d.seg=='policy'].reset_index(drop=True)
raw=load_loans(['id','split','bad','int_rate','funded_amnt','total_pymnt','mob_last_pymnt'],splits=('train',));eco=EconModel().fit(add_cash(raw.astype({'funded_amnt':float,'int_rate':float})));pd.set_option('display.width',250)
SC={'中性：客户和风险都不反应':dict(kappa=0.,beta_r=0.,beta_a=0.),'温和':dict(kappa=.25,beta_r=.05,beta_a=.20),'压力':dict(kappa=.60,beta_r=.15,beta_a=.50)}
def value(x,delta,m,s,fund=None,a0=.95):
    cfg=dict(CFG) if fund is None else dict(CFG,scenario_funding_cost_annual=fund);rate=np.clip(x.int_rate.to_numpy(float)+delta,.5,None);p=expit(logit(x.p_aware)+s['beta_r']*delta+s['beta_a']*np.log(m));acc=expit(logit(np.full(len(x),a0))-s['kappa']*delta)
    q=eco.parts(p,rate,x.funded_amnt.to_numpy(float)*m,cfg,param_rate=x.int_rate);return acc*q.ev.to_numpy(),acc,p,q
D=[-3,-2,-1,0,1,2,3,4,5,6];MM=[.5,.75,1.,1.25,1.5];rows=[]
for sn,s in SC.items():
    for dl in D:
        for m in MM:v,a,p,q=value(po,dl,m,s);rows.append(dict(scenario=sn,**s,delta_rate_pp=dl,amount_mult=m,sim_ev_per_application=v.mean(),sim_accept=a.mean(),sim_pd=p.mean(),sim_ev_total_musd=v.sum()/1e6))
G=save(pd.DataFrame(rows),'14_pricing_grid.csv')
print(G[G.amount_mult==1].pivot(index='delta_rate_pp',columns='scenario',values='sim_ev_per_application').round(1).to_string());print(G[G.delta_rate_pp==0].pivot(index='amount_mult',columns='scenario',values='sim_ev_per_application').round(1).to_string())
save(G.loc[G.groupby('scenario').sim_ev_per_application.idxmax()],'14_scenario_optimum.csv')
# ---- 盈亏平衡利率：按 PD 十档，E[净收益]=0 的利率（中性假设下求根）；与平台实际报价比较
dec=pd.qcut(po.p_aware.rank(method='first'),10,labels=False);rows=[]
for k in range(10):
    x=po[dec==k];lo,hi=-15.,40.
    for fc in (.02,.04,.06):
        l,h=lo,hi
        for _ in range(50):
            m=(l+h)/2;v=eco.parts(x.p_aware,np.clip(x.int_rate+m,.01,None),x.funded_amnt,dict(CFG,scenario_funding_cost_annual=fc),param_rate=x.int_rate).ev.sum();l,h=(m,h) if v<0 else (l,m)
        rows.append(dict(pd_decile=k+1,funding_cost=fc,mean_pd=x.p_aware.mean(),actual_bad_rate=x.bad.mean(),mean_quote=x.int_rate.mean(),breakeven_rate=np.clip(x.int_rate+m,.01,None).mean(),margin_pp=-m))
B=save(pd.DataFrame(rows),'14_breakeven_by_pd_decile.csv');print(B.pivot(index='pd_decile',columns='funding_cost',values='margin_pp').join(B[B.funding_cost==.04].set_index('pd_decile')[['mean_pd','mean_quote','breakeven_rate']]).round(3).to_string())
# ---- 翻转点
rows=[]
def root(f,l,h):
    if f(l)*f(h)>0:return np.nan
    for _ in range(50):
        m=(l+h)/2;l,h=(l,m) if f(l)*f(m)<=0 else (m,h)
    return (l+h)/2
base=value(po,0,1.,SC['中性：客户和风险都不反应'])[0].sum()
rows.append(dict(question='资金成本高到多少，“全部放款”的计划收益变成 0',value=root(lambda f:value(po,0,1.,SC['中性：客户和风险都不反应'],fund=f)[0].sum(),0,.2),unit='年化资金成本'))
rows.append(dict(question='κ 高到多少，加价 2 个百分点不再增加计划收益（β_r=0）',value=root(lambda k:value(po,2,1.,dict(kappa=k,beta_r=0.,beta_a=0.))[0].sum()-base,0,5),unit='κ'))
rows.append(dict(question='β_r 高到多少，加价 2 个百分点不再增加计划收益（κ=0）',value=root(lambda b:value(po,2,1.,dict(kappa=0.,beta_r=b,beta_a=0.))[0].sum()-base,0,2),unit='β_r'))
rows.append(dict(question='β_a 高到多少，额度提高到 1.5 倍不再增加计划收益（κ=0）',value=root(lambda b:value(po,0,1.5,dict(kappa=0.,beta_r=0.,beta_a=b))[0].sum()-base,0,3),unit='β_a'))
print(save(pd.DataFrame(rows),'14_flip_points.csv').round(4).to_string())
