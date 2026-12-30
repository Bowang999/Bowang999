"""Step 13: 约束与敏感性。风险收益前沿、预算敏感性、资金成本敏感性、两个对偶问题、求解器验证、月末批量 vs 逐笔审批、收益模型修正（事后探索）。"""
import sys,time,json
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from decision_lib import *
T0=time.time();d=pd.read_parquet(CACHE/'12_loans.parquet');te=d[d.seg=='test'].reset_index(drop=True);po=d[d.seg=='policy'].reset_index(drop=True);SH=CFG['main_budget_share'];pd.set_option('display.width',250)
months=lambda x:[np.flatnonzero(x.month.to_numpy()==m) for m in np.unique(x.month)]
base_loss={k:po['el_'+k].sum()/po.funded_amnt.sum() for k in ('blind','aware')}
def monthly(x,fn):
    k=np.zeros(len(x),bool);g=[]
    for i in months(x):
        r=fn(x.iloc[i]);k[i]=r['x'] if isinstance(r,dict) else r;g.append(r.get('gap',0) if isinstance(r,dict) else 0)
    return k,float(np.nanmax(g))
# ---- 1. 前沿：预算 × 损失率上限（看价格的 PD），同时给出同预算的 PD 排序
from joblib import Parallel,delayed
def cell(b,c):
    if c is None:
        kp,_=monthly(te,lambda s:greedy_budget(-s.p_blind.to_numpy(),s.funded_amnt.to_numpy(),b*s.funded_amnt.sum()));return dict(strategy='②按PD排序',budget_share=b,loss_cap_ratio=np.nan,**replay(te,kp))
    cap=c*base_loss['aware'];kp,g=monthly(te,lambda s:dual_select(s.ev_aware,s.funded_amnt,b*s.funded_amnt.sum(),s.el_aware,cap,iters=30));q=te[kp];A=q.funded_amnt.sum()
    return dict(strategy='④′组合选择',budget_share=b,loss_cap_ratio=c,loss_cap=cap,planned_loss_rate=safe_div(q.el_aware.sum(),A),planned_net_econ_musd=q.ev_aware.sum()/1e6,max_gap=g,**replay(te,kp))
rows=Parallel(n_jobs=4,backend='threading')(delayed(cell)(b,c) for b in CFG['budget_grid'] for c in [None]+CFG['loss_cap_grid'])
print('前沿用时',round(time.time()-T0),flush=True)
F=save(pd.DataFrame(rows),'13_frontier.csv');F['cap_breached']=F.loss_rate>F.loss_cap;save(F,'13_frontier.csv')
print(F[F.budget_share.isin([.6,.8,1.])][['strategy','budget_share','loss_cap_ratio','loss_cap','planned_loss_rate','loss_rate','capital_share','planned_net_econ_musd','net_econ_musd','roi_econ','max_gap']].round(4).to_string())
# ---- 2. 对偶问题：给定预期坏账率上限最大化放款额；给定最低通过率最小化预期损失
from scipy.optimize import linprog
def max_volume(a,p,b):                         # 坏账率按笔数计：Σ(p-b)x ≤ 0
    r=linprog(-a/1e6,A_ub=[p-b],b_ub=[0.],bounds=(0,1),method='highs');x=r.x>1-1e-7;ub=-r.fun*1e6;return dict(x=x,gap=(ub-a[x].sum())/ub if ub>0 else 0.)
rows=[]
for b in (.06,.08,.10,.12,.14):
    kp,g=monthly(te,lambda s:max_volume(s.funded_amnt.to_numpy(),s.p_blind.to_numpy(),b));rows.append(dict(problem='预期坏账率上限下最大化放款额',constraint=b,planned_bad_rate=te.p_blind[kp].mean() if kp.any() else np.nan,max_gap=g,**replay(te,kp)))
for f in (.5,.6,.7,.8,.9):
    def mn(s):n=int(np.ceil(f*len(s)));x=np.zeros(len(s),bool);x[np.argsort(s.el_blind.to_numpy(),kind='stable')[:n]]=True;return x
    kp,_=monthly(te,mn);rows.append(dict(problem='最低通过率下最小化预期损失金额',constraint=f,planned_bad_rate=te.p_blind[kp].mean(),planned_loss_musd=te.el_blind[kp].sum()/1e6,max_gap=0.,**replay(te,kp)))
s=te.iloc[months(te)[0]];n=int(np.ceil(.8*len(s)));lo=np.sort(s.p_blind.to_numpy())[:n].mean();rows.append(dict(problem='不可行示例：通过率≥80% 且预期坏账率≤5%（2015-01）',constraint=.05,planned_bad_rate=lo,max_gap=np.nan))
D=save(pd.DataFrame(rows),'13_dual_problems.csv');print(D[['problem','constraint','planned_bad_rate','bad_rate','approval_rate','funded_musd','net_econ_musd','max_gap']].round(4).to_string())
# ---- 3. 小样本穷举验证求解器
rng=np.random.default_rng(CFG['seed']);V=[]
for t in range(200):
    s=te.sample(14,random_state=int(rng.integers(1e9)));a=s.funded_amnt.to_numpy();v=s.ev_aware.to_numpy();l=s.el_aware.to_numpy();B=rng.uniform(.3,.9)*a.sum();c=rng.uniform(.6,1.2)*base_loss['aware']
    _,ex=brute_force(v,a,B,l,c);r=dual_select(v,a,B,l,c);ap=v[r['x']].sum();h_=lp_select(v,a,B,l,c);V.append(dict(exact=ex,approx=ap,dual_bound=r['bound'],highs_lp_bound=h_['bound'],gap_to_exact=(ex-ap)/ex if ex>1e-9 else 0.,bound_ok=r['bound']>=ex-1e-6,feasible=bool(a[r['x']].sum()<=B+1e-6 and (l-c*a)[r['x']].sum()<=1e-6)))
V=save(pd.DataFrame(V),'13_solver_check.csv');print('穷举验证 200 组×14 笔：全部可行',V.feasible.all(),'上界有效',V.bound_ok.all(),'与精确解平均差距',round(V.gap_to_exact.mean(),4),'最大',round(V.gap_to_exact.max(),4),'| 全月 LP 最大差距',F.max_gap.max())
H=[]
for i in months(te)[:2]:                       # 整月真实规模上与 HiGHS 的线性松弛最优值核对
    s=te.iloc[i];r=dual_select(s.ev_aware,s.funded_amnt,.8*s.funded_amnt.sum(),s.el_aware,.8*base_loss['aware']);h_=lp_select(s.ev_aware,s.funded_amnt,.8*s.funded_amnt.sum(),s.el_aware,.8*base_loss['aware']);H.append(dict(month=s.month.iloc[0],loans=len(s),dual_value=s.ev_aware[r['x']].sum(),dual_bound=r['bound'],highs_bound=h_['bound'],bound_rel_diff=r['bound']/h_['bound']-1,gap=r['gap']))
H=save(pd.DataFrame(H),'13_solver_vs_highs.csv');print(H.round(7).to_string())
# ---- 4. 月末批量 vs 逐笔即时审批（阈值取自上一个月；数据只有放款月，月内到达顺序随机化，取 20 次平均）
al=pd.concat([po[po.month=='2014-12'],te],ignore_index=True);M=months(al);rows=[]
C85=CFG['main_loss_cap_ratio']*base_loss['aware'];rule={}
for j in range(1,len(M)):                                    # 每月的阈值/影子价格只由上一个月的候选池算出
    pr=al.iloc[M[j-1]];s=al.iloc[M[j]];o=np.argsort(pr.p_blind.to_numpy());c=np.cumsum(pr.funded_amnt.to_numpy()[o]);th=pr.p_blind.to_numpy()[o][np.searchsorted(c,SH*c[-1])];rule['②按PD',j]=s.p_blind.to_numpy()<=th
    l1,l2=dual_select(pr.ev_aware,pr.funded_amnt,SH*pr.funded_amnt.sum(),pr.el_aware,C85)['duals'];rule['④′影子价格',j]=(s.ev_aware-l1*s.funded_amnt-l2*(s.el_aware-C85*s.funded_amnt)).to_numpy()>0
for tag in ('②按PD','④′影子价格'):
    R=[]
    for sd in range(20 if not SMOKE else 2):
        rg=np.random.default_rng(sd);kp=np.zeros(len(al),bool);ex=0
        for j in range(1,len(M)):                            # 为与批量策略可比，给同样的当月预算；预算用完即停
            amt=al.funded_amnt.to_numpy()[M[j]];o=rg.permutation(np.flatnonzero(rule[tag,j]));x=np.cumsum(amt[o])<=SH*amt.sum();ex+=int(not x.all());kp[M[j][o[x]]]=True
        t_=(al.seg=='test').to_numpy();R.append(dict(replay(al[t_],kp[t_]),months_budget_exhausted=ex))
    rows.append(dict(strategy=tag,mode='逐笔审批（上月阈值/影子价格）',**pd.DataFrame(R).mean().to_dict()))
    kp,_=monthly(te,(lambda s:greedy_budget(-s.p_blind.to_numpy(),s.funded_amnt.to_numpy(),SH*s.funded_amnt.sum())) if tag=='②按PD' else (lambda s:dual_select(s.ev_aware,s.funded_amnt,SH*s.funded_amnt.sum(),s.el_aware,CFG['main_loss_cap_ratio']*base_loss['aware'])));rows.append(dict(strategy=tag,mode='月末批量',**replay(te,kp)))
O=save(pd.DataFrame(rows),'13_online_vs_batch.csv');print(O[['strategy','mode','approval_rate','capital_share','bad_rate','net_econ_musd','months_budget_exhausted']].round(4).to_string())
# ---- 5. 资金成本敏感性：同一批贷款，成本假设变化时哪种策略最好（重新选择，不只是重新计价）
eco=EconModel();tr=d[d.seg=='train'];rows=[]
raw=load_loans(['id','split','bad','int_rate','funded_amnt','total_pymnt','mob_last_pymnt'],splits=('train',));raw=add_cash(raw.astype({'funded_amnt':float,'int_rate':float}));eco.fit(raw)
for c in (0.,.02,.04,.06):
    cf=dict(CFG,scenario_funding_cost_annual=c);z=te.copy();z['ev_c']=eco.parts(z.p_aware,z.int_rate,z.funded_amnt,cf).ev.to_numpy();z['net_econ']=z.net_hist-z.funded_amnt*z.bal_years*(c+CFG['scenario_servicing_annual'])-CFG['scenario_fixed_cost_per_loan']
    for n,fn in (('①全部放款',lambda s:np.ones(len(s),bool)),('②按PD排序 80%预算',lambda s:greedy_budget(-s.p_blind.to_numpy(),s.funded_amnt.to_numpy(),SH*s.funded_amnt.sum())),('③′预期净收益率 80%预算',lambda s:greedy_budget((s.ev_c/s.funded_amnt).to_numpy(),s.funded_amnt.to_numpy(),SH*s.funded_amnt.sum(),(s.ev_c>0).to_numpy()))):
        kp,_=monthly(z,fn);rows.append(dict(funding_cost=c,strategy=n,**replay(z,kp)))
S=save(pd.DataFrame(rows),'13_funding_cost_sensitivity.csv');print(S.pivot(index='funding_cost',columns='strategy',values='net_econ_musd').round(2).to_string())
# ---- 6. 事后探索：用 2014Q4 的“实际损失/计划损失”按利率档修正预期损失后再选（看过 2015 结果后才加，不作主结论）
E=np.r_[-np.inf,eco.edges,np.inf];pb=np.digitize(po.int_rate,eco.edges,right=True);tb=np.digitize(te.int_rate,eco.edges,right=True);mult=[]
for k in range(len(E)-1):
    z=po[pb==k];mult.append(-z.net_hist[z.bad==1].sum()/z.el_aware.sum())
z=te.copy();z['ev_fix']=z.ev_aware-(np.array(mult)[tb]-1)*z.el_aware;kp,_=monthly(z,lambda s:greedy_budget((s.ev_fix/s.funded_amnt).to_numpy(),s.funded_amnt.to_numpy(),SH*s.funded_amnt.sum(),(s.ev_fix>0).to_numpy()))
P=save(pd.DataFrame([dict(strategy='③″ 预期净收益率 + 2014Q4 损失修正（事后探索）',multipliers=' '.join(f'{m:.3f}' for m in mult),planned_net_econ_musd=z.ev_fix[kp].sum()/1e6,**replay(z,kp))]),'13_posthoc_loss_adjustment.csv');print(P.T.to_string());print('用时',round(time.time()-T0))
