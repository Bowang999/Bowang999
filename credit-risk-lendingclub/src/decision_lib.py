"""决策层公共函数：现金流近似、预期收益、校准、组合选择。只放纯函数，供 09–15 步和 tests/ 共用。
金额口径：
  历史口径净回款 = total_pymnt - funded_amnt（total_pymnt 已含 recoveries，不能再加一次）
  经济净收益     = 历史口径净回款 - 假设资金成本 - 假设运营成本（情景参数见 configs/decision.json）"""
import json,os,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import ROOT,WORK,RES,CATEGORICAL
CFG=json.load(open(ROOT/'configs'/'decision.json',encoding='utf-8'))
SMOKE=os.environ.get('CREDIT_SMOKE')=='1'
EXP=CFG['experiment'] if not SMOKE else 'smoke_'+CFG['experiment']
OUT=RES/EXP;CACHE=WORK/EXP
for _d in (OUT,CACHE):_d.mkdir(parents=True,exist_ok=True)
TERM_M=36
def save(df,name,index=False):
    df.to_csv(OUT/name,index=index,encoding='utf-8-sig');return df
# Windows 上 LightGBM 自己读写文件时不认识中文路径，所以由 Python 读写文件内容
def save_booster(m,path):
    with open(path,'w',encoding='utf-8',newline='\n') as f:f.write(m.model_to_string())
def load_booster(path):
    import lightgbm as lgb
    with open(path,encoding='utf-8') as f:return lgb.Booster(model_str=f.read())
def load_loans(columns=None,splits=('train','valid','test')):
    d=pd.read_parquet(WORK/'model_data.parquet',columns=columns,filters=[('split','in',list(splits))]).reset_index(drop=True)
    if SMOKE:                                   # 烟雾测试：按 id 哈希抽样，各切分同比例
        h=pd.util.hash_pandas_object(d.id,index=False)%10000;d=d[h<CFG['smoke_fraction']*10000].reset_index(drop=True)
    return d
def seg(month):
    """train / calib / policy / test，由放款月份唯一决定。"""
    c,p=CFG['calib_months'],CFG['policy_months'];m=month.astype(str)
    return pd.Series(np.select([m<=TRAIN_END,(m>=c[0])&(m<=c[1]),(m>=p[0])&(m<=p[1]),(m>='2015-01')&(m<='2015-12')],['train','calib','policy','test'],'none'),index=month.index)
TRAIN_END='2014-06'
# ------------------------------------------------------------------ 指标
def ks(y,p):
    """按分数从高到低累计；同分的样本作为一组同时进入，避免并列顺序影响结果。"""
    y=np.asarray(y,float);p=np.asarray(p,float);o=np.argsort(-p,kind='stable');y=y[o];p=p[o]
    last=np.r_[p[1:]!=p[:-1],True];b=(np.cumsum(y)/y.sum())[last];g=(np.cumsum(1-y)/(1-y).sum())[last];return float(np.max(np.abs(b-g)))
logit=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
expit=lambda z:1/(1+np.exp(-np.asarray(z,float)))
def ece(y,p,k=10):
    q=pd.qcut(pd.Series(p).rank(method='first'),k,labels=False);g=pd.DataFrame(dict(y=np.asarray(y),p=np.asarray(p),q=q.to_numpy())).groupby('q').agg(y=('y','mean'),p=('p','mean'),n=('y','size'))
    return float((g.n*(g.y-g.p).abs()).sum()/g.n.sum())
# ------------------------------------------------------------------ 校准（只在校准段拟合）
class Calibrator:
    """kind: none / platt / isotonic / platt_price。platt_price 多用一个报价利率：报价在放款决策时已知，
    但它是平台评级的产物，因此不进 PD 模型，只作为校准的可选输入并单独报告。"""
    def __init__(s,kind):s.kind=kind
    def _x(s,p,rate):return np.c_[logit(p)] if s.kind=='platt' else np.c_[logit(p),np.asarray(rate,float)/10]
    def fit(s,p,y,rate=None):
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        if s.kind=='isotonic':s.m=IsotonicRegression(out_of_bounds='clip',y_min=1e-4,y_max=1-1e-4).fit(p,y)
        elif s.kind!='none':s.m=LogisticRegression(C=1e6,max_iter=1000).fit(s._x(p,rate),y)
        return s
    def predict(s,p,rate=None):
        p=np.asarray(p,float)
        if s.kind=='none':return p
        return s.m.predict(p) if s.kind=='isotonic' else s.m.predict_proba(s._x(p,rate))[:,1]
# ------------------------------------------------------------------ 等额本息现金流
def monthly_rate(int_rate_pct):return np.asarray(int_rate_pct,float)/1200.
def annuity(amount,int_rate_pct,n=TERM_M):
    r=monthly_rate(int_rate_pct);a=np.asarray(amount,float);return np.where(r>0,a*r/(1-(1+np.where(r>0,r,1))**-n),a/n)
def contractual_interest(int_rate_pct,n=TERM_M):
    """每 1 元本金按合同全部还清时的利息总额。"""
    return annuity(1.,int_rate_pct,n)*n-1
def balance_table(int_rate_pct,n=TERM_M):
    """第 0..n 期期末、每 1 元本金的合同余额；返回 (n+1, 样本数)。"""
    r=np.atleast_1d(monthly_rate(int_rate_pct));k=np.arange(n+1)[:,None];r_=np.where(r>0,r,1e-9);inst=np.atleast_1d(annuity(1.,int_rate_pct,n));g=np.expm1(k*np.log1p(r_))   # expm1 避免零利率时的精度损失
    return np.clip(1+g-inst*g/r_,0,None)
def balance_years(int_rate_pct,mob,bad,to_co,n=TERM_M):
    """每 1 元本金占用的“余额×年”。正常：按合同余额走到最后还款月为止；
    坏账：按合同余额走到最后还款月，之后余额停在原处，直到核销（最后还款后 to_co 个月，假设）。"""
    B=balance_table(int_rate_pct,n);cum=np.vstack([np.zeros(B.shape[1]),np.cumsum(B,0)])/12.   # cum[m] = 前 m 个月的期初余额之和
    m=np.clip(np.nan_to_num(np.asarray(mob,float),nan=0).astype(int),0,n);j=np.arange(B.shape[1]);base=cum[m,j]
    return base+np.where(np.asarray(bad)==1,B[m,j]*to_co/12.,0.)
def add_cash(d,cfg=CFG):
    """事后结果列，只用于训练期估计参数和回放评价，不得作为事前输入。"""
    d=d.copy();d['net_hist']=d.total_pymnt.astype(float)-d.funded_amnt.astype(float)
    by=balance_years(d.int_rate,d.mob_last_pymnt,d.bad,cfg['scenario_months_to_chargeoff']);d['bal_years']=by
    d['cost']=d.funded_amnt*by*(cfg['scenario_funding_cost_annual']+cfg['scenario_servicing_annual'])+cfg['scenario_fixed_cost_per_loan']
    d['net_econ']=d.net_hist-d.cost;return d
class EconModel:
    """透明的预期收益模型，参数只在训练期估计，按报价利率分档：
      good_ratio = 正常贷款实收净利息 / 合同利息总额（<1 是因为提前还款）
      lgd_net    = 坏账贷款的（放款额 - 全部回款）/ 放款额；已含违约前收到的本息和回收额，不再另扣
      by_good/by_bad = 占用的余额年数，用来算资金成本
    E[净收益] = A*[(1-PD)*good_ratio*合同利息 - PD*lgd_net] - A*(资金成本率+服务费率)*E[余额年数] - 固定成本"""
    def fit(s,tr,cfg=CFG):
        s.cfg=dict(cfg);q=np.quantile(tr.int_rate,np.linspace(0,1,cfg['n_rate_bins']+1)[1:-1]);s.edges=np.unique(q);b=s._bin(tr.int_rate);rows=[]
        tr=tr.assign(b=b,ci=contractual_interest(tr.int_rate))
        for k in range(len(s.edges)+1):
            g=tr[(tr.b==k)&(tr.bad==0)];x=tr[(tr.b==k)&(tr.bad==1)]
            rows.append(dict(rate_bin=k,rate_lo=-np.inf if k==0 else s.edges[k-1],rate_hi=np.inf if k==len(s.edges) else s.edges[k],n_good=len(g),n_bad=len(x),good_ratio=g.net_hist.sum()/(g.ci*g.funded_amnt).sum(),
                lgd_net=-x.net_hist.sum()/x.funded_amnt.sum(),by_good=np.average(g.bal_years,weights=g.funded_amnt),by_bad=np.average(x.bal_years,weights=x.funded_amnt)))
        s.table=pd.DataFrame(rows);return s
    def _bin(s,rate):return np.searchsorted(s.edges,np.asarray(rate,float),side='left')
    def parts(s,pd_,rate,amount,cfg=None,param_rate=None):
        """param_rate：情景模拟改变报价时，行为参数仍按原利率分档取值，避免报价跨档造成假跳变。"""
        c=cfg or s.cfg;t=s.table;b=s._bin(rate if param_rate is None else param_rate);A=np.asarray(amount,float);p=np.asarray(pd_,float)
        inc=(1-p)*t.good_ratio.to_numpy()[b]*contractual_interest(rate)*A;loss=p*t.lgd_net.to_numpy()[b]*A
        by=(1-p)*t.by_good.to_numpy()[b]+p*t.by_bad.to_numpy()[b];fund=A*by*c['scenario_funding_cost_annual'];serv=A*by*c['scenario_servicing_annual'];fix=np.full(len(A),float(c['scenario_fixed_cost_per_loan']))
        return pd.DataFrame(dict(exp_income=inc,exp_loss=loss,funding=fund,servicing=serv,fixed=fix,ev=inc-loss-fund-serv-fix))
# ------------------------------------------------------------------ 组合选择
def lp_select(value,amount,budget,loss=None,cap=None,fill=300):
    """max Σ v x  s.t. Σ a x ≤ budget；若给 cap：Σ (loss - cap*a) x ≤ 0。x∈{0,1}。
    解线性松弛（最多 2 个小数解），小数解取 0 后按单位价值试填。返回 x、LP 上界、相对差距、影子价格。"""
    from scipy.optimize import linprog
    v=np.asarray(value,float);a=np.asarray(amount,float);A=[a/1e6];b=[budget/1e6]
    if cap is not None:A.append((np.asarray(loss,float)-cap*a)/1e6);b.append(0.)
    r=linprog(-v/1e6,A_ub=np.array(A),b_ub=np.array(b),bounds=(0,1),method='highs')
    if r.status!=0:return dict(status='infeasible' if r.status==2 else f'solver_{r.status}',x=np.zeros(len(v),bool),bound=0.,gap=np.nan,duals=np.zeros(len(b)))
    x=r.x>1-1e-7;A=np.array(A);b=np.array(b);use=A@x
    while len(b)>1 and use[1]>b[1]+1e-12:      # 舍掉的小数解可能是拉低损失率的贷款，舍入后要修复：先去掉“超限/价值”最大的
        i=np.flatnonzero(x);i=i[A[1][i]>0];j=i[np.argmax(A[1][i]/np.maximum(v[i],1e-9))];x[j]=False;use=A@x
    dual=-r.ineqlin.marginals;red=v/1e6-dual@A;cand=np.flatnonzero(~x&(v>0));cand=cand[np.argsort(-red[cand],kind='stable')][:fill]
    for i in cand:
        if np.all(use+A[:,i]<=b+1e-12):x[i]=True;use=use+A[:,i]
    ub=-r.fun*1e6;val=float(v[x].sum());return dict(status='ok',x=x,bound=ub,gap=(ub-val)/ub if ub>0 else 0.,duals=dual)
def dual_select(value,amount,budget,loss,cap,iters=45,fill=300):
    """与 lp_select 同一问题的快速解法：对损失率约束的影子价格 μ 二分，给定 μ 时退化为按 (v-μ(l-cap*a))/a 排序的背包问题。
    返回可行的 0/1 解和对偶上界；上界对任何 λ,μ≥0 都有效，所以差距是真实的最优性保证。大规模分月求解用它，HiGHS 用来核对。"""
    v=np.asarray(value,float);a=np.asarray(amount,float);h=np.asarray(loss,float)-cap*a;best=[np.inf,0.,0.]
    def knap(mu):
        w=v-mu*h;o=np.argsort(-w/a,kind='stable');o=o[w[o]>0];c=np.cumsum(a[o]);k=int(np.searchsorted(c,budget+1e-6,side='right'));lam=float(w[o[k]]/a[o[k]]) if k<len(o) else 0.
        x=np.zeros(len(v),bool);x[o[:k]]=True;ub=lam*budget+np.maximum(w-lam*a,0).sum()
        if ub<best[0]:best[:]=[ub,lam,mu]
        return x,w
    x,w=knap(0.);mu=0.
    if h[x].sum()>1e-9:
        lo,hi=0.,1.
        while h[knap(hi)[0]].sum()>1e-9 and hi<1e6:lo=hi;hi*=4
        for _ in range(iters):
            m=(lo+hi)/2;lo,hi=(m,hi) if h[knap(m)[0]].sum()>1e-9 else (lo,m)
        mu=hi;x,w=knap(mu)
    B=budget-a[x].sum();H=-h[x].sum();cand=np.flatnonzero(~x&(v>0));cand=cand[np.argsort(-(w/a)[cand],kind='stable')][:fill]
    for i in cand:
        if a[i]<=B+1e-9 and h[i]<=H+1e-9:x[i]=True;B-=a[i];H-=h[i]
    val=float(v[x].sum());ub=best[0];return dict(status='ok',x=x,bound=ub,gap=(ub-val)/ub if ub>0 else 0.,duals=np.array(best[1:]))
def brute_force(value,amount,budget,loss=None,cap=None):
    n=len(value);assert n<=20;m=((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(float);ok=m@amount<=budget+1e-9
    if cap is not None:ok&=m@(np.asarray(loss)-cap*np.asarray(amount))<=1e-9
    val=np.where(ok,m@value,-np.inf);i=int(np.argmax(val));return m[i].astype(bool),float(val[i])
def greedy_budget(priority,amount,budget,positive=None):
    """按 priority 从高到低放款，放不下的跳过，直到用完预算；positive=False 的不放。"""
    o=np.argsort(-np.asarray(priority,float),kind='stable');a=np.asarray(amount,float)
    if positive is not None:o=o[np.asarray(positive)[o]]
    c=np.cumsum(a[o]);k=int(np.searchsorted(c,budget+1e-6,side='right'));x=np.zeros(len(a),bool);x[o[:k]]=True;left=budget-(c[k-1] if k else 0)
    for i in o[k:k+300]:
        if a[i]<=left:x[i]=True;left-=a[i]
    return x
def safe_div(a,b):return float(a/b) if b else float('nan')      # 零放款时比率没有定义，返回 NaN 而不是 0
def replay(d,x):
    """回放：被选中的历史合同事后实际发生了什么。"""
    s=d[np.asarray(x,bool)];A=float(s.funded_amnt.sum());bad=s[s.bad==1]
    return dict(loans=len(s),approval_rate=safe_div(len(s),len(d)),funded_musd=A/1e6,capital_share=safe_div(A,float(d.funded_amnt.sum())),bad_rate=safe_div(float(s.bad.sum()),len(s)),
        loss_rate=safe_div(float(-bad.net_hist.sum()),A),net_hist_musd=float(s.net_hist.sum())/1e6,net_econ_musd=float(s.net_econ.sum())/1e6,roi_hist=safe_div(float(s.net_hist.sum()),A),roi_econ=safe_div(float(s.net_econ.sum()),A))
def add_fe(d,F):
    """与 08_stronger_model.py 完全相同的 16 个衍生特征（08 步保持原样，这里复用同一套公式）。"""
    X=d[F].astype('float32');s=lambda a,b:(a/b.where(b>0)).astype('float32')
    X['fe_loan_to_bc_limit']=s(d.loan_amnt,d.total_bc_limit);X['fe_loan_to_rev_limit']=s(d.loan_amnt,d.total_rev_hi_lim);X['fe_revbal_to_rev_limit']=s(d.revol_bal,d.total_rev_hi_lim)
    X['fe_bal_ex_mort_to_inc']=s(d.total_bal_ex_mort,d.annual_inc);X['fe_cur_bal_to_hi_cred']=s(d.tot_cur_bal,d.tot_hi_cred_lim);X['fe_il_limit_to_inc']=s(d.total_il_high_credit_limit,d.annual_inc)
    X['fe_new_acc_share']=s(d.acc_open_past_24mths,d.total_acc);X['fe_open_share']=s(d.open_acc,d.total_acc);X['fe_bc_sat_share']=s(d.num_bc_sats,d.num_bc_tl);X['fe_actv_rev_share']=s(d.num_actv_rev_tl,d.num_rev_accts)
    X['fe_monthly_debt']=(d.dti/100*d.annual_inc/12).astype('float32');X['fe_pay_to_inc']=s(d.loan_amnt/36*12,d.annual_inc);X['fe_log_inc']=np.log1p(d.annual_inc).astype('float32')
    X['fe_inc_per_acc']=s(d.annual_inc,d.total_acc);X['fe_n_missing']=d[F].isna().sum(axis=1).astype('float32');X['fe_derog_any']=((d.pub_rec.fillna(0)+d.tax_liens.fillna(0)+d.collections_12_mths_ex_med.fillna(0))>0).astype('float32')
    for f in CATEGORICAL:X[f]=pd.Categorical(d[f].fillna('missing').astype(str),categories=CAT_LEVELS[f])
    return X
CAT_LEVELS={'home_ownership':['ANY','MORTGAGE','NONE','OTHER','OWN','RENT','missing'],'verification_status':['Not Verified','Source Verified','Verified','missing'],
 'purpose':['car','credit_card','debt_consolidation','educational','home_improvement','house','major_purchase','medical','moving','other','renewable_energy','small_business','vacation','wedding','missing']}
