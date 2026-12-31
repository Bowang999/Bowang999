"""报告、README 的主要数字必须和结果表一致；另测数据位置设置、中文路径存取模型。只读 results/ 与 docs/，不需要原始数据。"""
import os,subprocess,sys
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
D=ROOT/'results'/'decision_v1';T=lambda n:pd.read_csv(D/f'{n}.csv');REP='docs/决策优化研究报告.md'
mi=lambda s:s.replace('-','−')
def need(name,items):
    t=(ROOT/name).read_text(encoding='utf-8');miss=[i for i in items if i not in t];assert not miss,f'{name} 里找不到：{miss}'
def test_versions_table():
    v=T('17_versions');a,b,c=(v.iloc[i] for i in range(3))
    need(REP,[f'| ② 按 PD 从低到高 | **{a.net_pd:.2f}** | {b.net_pd:.2f} | {c.net_pd:.2f} |','| ③′ 按单位资金预期净收益 | '+' | '.join(f'{x.net_return:.2f}' for x in (a,b,c))+' |','| ③′ 减 ② | '+' | '.join(mi(f'{x["diff"]:.2f}') for x in (a,b,c))+' |',
               '| 按贷款抽样的 95% 区间 | '+' | '.join(mi(f'{x.lo95:.2f} 至 {x.hi95:.2f}') for x in (a,b,c))+' |','| 2014Q4 上②比③′多赚 | '+' | '.join(f'{x.margin_2014Q4_musd:.3f}' for x in (a,b,c))+' |','| 第 08 步最终模型的 2015 AUC | '+' | '.join(f'{x.step08_auc_2015:.4f}' for x in (a,b,c))+' |',
               f'{v.net_pd.min()*100:,.0f} 至 {v.net_pd.max()*100:,.0f} 万'])
    assert v.order_2015.nunique()==1 and v.main_strategy_2014Q4.nunique()==1                       # “策略排序不变”
    assert (v.cost6_return>v.cost6_pd).all() and (v.hi95<0).all()
def test_main_version_is_the_published_result():
    v=T('17_versions').iloc[0];s=T('12_strategy_comparison');s=s[s.segment.str.contains('2015')&s.strategy.str.startswith('② ')].iloc[0];assert v.net_pd==pytest.approx(s.net_econ_musd,abs=1e-9)
    for f in (REP,'docs/面试复习.md'):
        if (ROOT/f).exists():need(f,[f'{s.net_econ_musd*100:,.0f} 万'])
    need('README.md',[f'| {s.net_econ_musd:.1f} |'])
def test_strategy_rows():
    s=T('12_strategy_comparison');s=s[s.segment.str.contains('2015')].set_index(s[s.segment.str.contains('2015')].strategy.str.split(' ').str[0])
    need(REP,[f'{s.loans[k]:,.0f} | {s.funded_musd[k]:,.1f} | {s.bad_rate[k]:.1%} |' for k in ('⓪','①','②','③′','④′')])
def test_quantile_rule_wording():
    r=T('09_number_sources').iloc[-1];assert '80% 分位数' in r.explanation and 'int(0.8n)' not in r.explanation
    t=(ROOT/REP).read_text(encoding='utf-8');assert 'int(0.8n)' not in t and '226,229 笔' in t
def test_locations_can_be_set(tmp_path):
    e=dict(os.environ,CREDIT_DATA_DIR=str(tmp_path/'数据'),CREDIT_WORK_DIR=str(tmp_path/'中间'),CREDIT_RESULTS_DIR=str(tmp_path/'结果'),PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    r=subprocess.run([sys.executable,'-c',"import config as c;print(c.RAW,c.WORK,c.RES);c.raw_file('accepted_2007_to_2018Q4')"],cwd=ROOT,env=e,capture_output=True,text=True,encoding='utf-8')
    assert all(str(tmp_path/k) in r.stdout for k in ('数据','中间','结果')) and r.returncode!=0 and 'CREDIT_DATA_DIR' in r.stderr
def test_booster_roundtrip_in_chinese_path(tmp_path):
    import lightgbm as lgb,decision_lib as L
    r=np.random.default_rng(0);x=r.normal(size=(500,4));y=(x[:,0]+r.normal(size=500)>0).astype(int);m=lgb.train(dict(objective='binary',verbose=-1,num_threads=1),lgb.Dataset(x,y),10)
    f=tmp_path/'模型.txt';L.save_booster(m,f);assert np.array_equal(L.load_booster(f).predict(x),m.predict(x))
def test_new_batch_table_and_lock():
    E=ROOT/'results'/'extra_2016';c=pd.read_csv(E/'18_comparison.csv').set_index('case');s=pd.read_csv(E/'18_strategies.csv');K=['主口径（只含已有结果的贷款）','全部最好','全部最坏'];f=lambda v:mi(f'{v:.2f}')
    n=lambda k,x:float(s[(s.case==k)&s.strategy.str.startswith(x)].net_econ_musd.iloc[0])
    need(REP,['| ① 全部放款 | '+' | '.join(f(n(k,'①')) for k in K)+' |','| ③′ 按单位资金预期净收益 | '+' | '.join(f(n(k,'③′')) for k in K)+' |',f'| **② 按 PD 从低到高** | **{f(n(K[0],"② "))}** | {f(n(K[1],"② "))} | {f(n(K[2],"② "))} |',
               f'| **② 减 ③′** | **+{c.pd_minus_return_musd[K[0]]:.2f}** | +{c.pd_minus_return_musd[K[1]]:.2f} | +{c.pd_minus_return_musd[K[2]]:.2f} |','| 按贷款抽样的 95% 区间 | '+' | '.join(f'{c.lo95[k]:.2f} 至 {c.hi95[k]:.2f}' for k in K)+' |'])
    assert pd.read_csv(E/'18_gates.csv').passed.all()
    import hashlib,json                                      # 锁定之后，方案和代码都没有改过
    L=json.loads((E/'LOCK.json').read_text(encoding='utf-8'))['sha256']
    for p in ('docs/补充检验方案.md','src/18_new_batch_2016.py','src/decision_lib.py'):assert hashlib.sha256((ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==L[Path(p).name],p
