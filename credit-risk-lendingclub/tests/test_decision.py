"""决策层回归测试：python -m pytest -q
纯函数测试不需要数据；标了 needs_data 的测试在没有 work/model_data.parquet 时自动跳过。"""
import subprocess,sys
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
import decision_lib as L
from config import POST_ORIGINATION,LENDER_OUTPUT,WORK
needs_data=pytest.mark.skipif(not (WORK/'model_data.parquet').exists(),reason='没有本地数据')
def loans(n=60,seed=0):
    r=np.random.default_rng(seed);d=pd.DataFrame(dict(id=[str(i) for i in range(n)],funded_amnt=r.integers(1,30,n)*1000.,int_rate=r.uniform(6,24,n),bad=(r.random(n)<.2).astype(float),mob_last_pymnt=r.integers(1,36,n).astype(float)));d['total_pymnt']=np.where(d.bad==1,d.funded_amnt*.6,d.funded_amnt*1.15);d['recoveries']=np.where(d.bad==1,d.funded_amnt*.1,0.);return L.add_cash(d)
def test_annuity_known_value():
    assert L.annuity(10000,12.)==pytest.approx(332.1431,abs=1e-3)              # 1%/月、36 期的教科书值
    assert L.annuity(3600,0.)==pytest.approx(100.);assert L.balance_table([12.])[36,0]==pytest.approx(0,abs=1e-9);assert L.balance_table([12.])[1,0]==pytest.approx(1.01-.03321431,abs=1e-6)
def test_balance_years_hand():
    assert L.balance_years([0.],[36],[0],5)[0]==pytest.approx(sum((36-k)/36 for k in range(36))/12)
    assert L.balance_years([0.],[0],[1],5)[0]==pytest.approx(5/12)              # 一次没还：全额占用到核销
    assert L.balance_years([0.],[np.nan],[1],5)[0]==pytest.approx(5/12)
def test_recoveries_not_double_counted():
    d=loans();assert np.allclose(d.net_hist,d.total_pymnt-d.funded_amnt);e=d.copy();e['recoveries']=1e9;assert np.allclose(L.add_cash(e).net_hist,d.net_hist)
def test_expected_loss_is_counted_once():
    d=loans(400);m=L.EconModel().fit(d);p=np.full(5,.1);q=m.parts(p,d.int_rate[:5],d.funded_amnt[:5]);assert np.allclose(q.ev,q.exp_income-q.exp_loss-q.funding-q.servicing-q.fixed)
    z=m.parts(np.ones(5),d.int_rate[:5],d.funded_amnt[:5]);assert np.allclose(z.exp_income,0) and np.allclose(z.exp_loss,m.table.lgd_net.to_numpy()[m._bin(d.int_rate[:5])]*d.funded_amnt[:5])
@pytest.mark.parametrize('seed',range(20))
def test_solver_feasible_and_bounded(seed):
    r=np.random.default_rng(seed);a=r.integers(1,30,14)*1000.;v=r.normal(200,400,14);l=r.uniform(0,.12,14)*a;B=.5*a.sum();_,ex=L.brute_force(v,a,B,l,.05)
    for f in (L.lp_select,L.dual_select):
        s=f(v,a,B,l,.05);x=s['x'];assert a[x].sum()<=B+1e-6 and (l[x]-.05*a[x]).sum()<=1e-6;assert s['bound']>=ex-1e-6>=v[x].sum()-2e-6
def test_budget_never_exceeded():
    d=loans();a=d.funded_amnt.to_numpy()
    for b in (0,.01,.3,1.):assert a[L.greedy_budget(-d.int_rate,a,b*a.sum())].sum()<=b*a.sum()+1e-6
def test_infeasible_reported():
    a=np.array([1000.,2000.]);r=L.lp_select([1.,1.],a,-1.,a*.1,.05);assert r['status']=='infeasible' and not r['x'].any()
def test_zero_loans_gives_nan_not_zero():
    r=L.replay(loans(),np.zeros(60,bool));assert r['loans']==0 and np.isnan(r['bad_rate']) and np.isnan(r['loss_rate']) and np.isnan(r['roi_econ']) and r['net_econ_musd']==0
def test_ks_ignores_order_of_ties():
    y=np.array([1,0,1,0,0,1]);p=np.array([.5]*6);assert L.ks(y,p)==pytest.approx(0);assert L.ks(y[::-1],p)==pytest.approx(0);assert L.ks([1,1,0,0],[.9,.8,.2,.1])==pytest.approx(1)
def test_segments_disjoint_and_ordered():
    m=pd.Series(['2014-06','2014-07','2014-09','2014-10','2014-12','2015-01','2015-12','2016-01']);assert list(L.seg(m))==['train','calib','calib','policy','policy','test','test','none']
def test_calibrator_uses_only_fit_rows():
    r=np.random.default_rng(0);p=r.uniform(.02,.5,2000);y=(r.random(2000)<p).astype(int)
    for k in ('platt','isotonic'):
        a=L.Calibrator(k).fit(p[:1000],y[:1000]).predict(p);y2=y.copy();y2[1000:]=1-y2[1000:];assert np.allclose(a,L.Calibrator(k).fit(p[:1000],y2[:1000]).predict(p));assert np.all(np.diff(a[np.argsort(p)])>=-1e-12)
def test_cli_keeps_old_steps():
    o=subprocess.run([sys.executable,str(ROOT/'run_all.py'),'--list'],capture_output=True,text=True,encoding='utf-8',env=dict(__import__('os').environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8'));assert o.returncode==0;ids=[l.split()[0] for l in o.stdout.splitlines() if l.strip()];assert ids==[f'{i:02d}' for i in range(1,17)]
@needs_data
def test_no_post_origination_or_price_field_in_features():
    F=set((WORK/'features.txt').read_text().split());assert not F&set(POST_ORIGINATION) and not F&set(LENDER_OUTPUT) and not any(f.startswith('last_') for f in F)
@needs_data
def test_labels_final_in_modelling_splits():
    d=pd.read_parquet(WORK/'model_data.parquet',columns=['split','bad','loan_status','month']);x=d[d.split!='monitor'];assert x.bad.isin([0,1]).all() and set(x.loan_status.unique())<={'Fully Paid','Charged Off','Default'} and x.month.max()=='2015-12'
@needs_data
def test_results_reconcile():
    f=ROOT/'results'/'decision_v1'/'12_strategy_comparison.csv'
    if not f.exists():pytest.skip('先运行 --group decision')
    t=pd.read_csv(f);t=t[t.segment.str.startswith('2015')&t.planned_loss_rate.notna()];al=pd.read_csv(f);al=al[al.segment.str.startswith('2015')&al.strategy.str.startswith('①')].iloc[0];assert (t.funded_musd<=.8*al.funded_musd+1e-6).all();assert al.loans==282787
