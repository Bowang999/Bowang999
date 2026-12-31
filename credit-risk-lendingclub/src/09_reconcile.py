"""Step 09: 旧结果对账。按 id 连接三张表，复算 A/B/C 三组旧数字并标明来源；审计标签、字段和标签成熟时间。
只读旧表，输出写到 results/decision_v1/，不改动 02–08 步的任何结果。"""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parent))
from decision_lib import *
from config import POST_ORIGINATION,LENDER_OUTPUT
import pyarrow.parquet as pq
full=pd.read_parquet(WORK/'model_data.parquet',columns=['id','month','split','bad','loan_status','funded_amnt','total_pymnt','recoveries','int_rate','mob_last_pymnt'])
s=pd.read_parquet(WORK/'scores.parquet',columns=['id','split','bad','p_scorecard','p_lgbm','fico','total_pymnt','funded_amnt']);f=pd.read_parquet(WORK/'scores_final.parquet')
chk=[('model_data id 唯一',full.id.is_unique,len(full)),('scores id 唯一',s.id.is_unique,len(s)),('scores_final id 唯一',f.id.is_unique,len(f)),
 ('scores 与 model_data 的 id 完全一致',set(s.id)==set(full.id),len(s)),('scores_final 覆盖且只覆盖 train/valid/test',set(f.id)==set(full.id[full.split!='monitor']),len(f))]
j=full.merge(s[['id','split','bad','p_scorecard','p_lgbm']],on='id',suffixes=('','_s'),validate='1:1').merge(f,on='id',how='left',validate='1:1')
chk+=[('按 id 连接后切分标签一致',bool((j.split==j.split_s).all()),len(j)),('按 id 连接后 bad 一致',bool(((j.bad==j.bad_s)|(j.bad.isna()&j.bad_s.isna())).all()),len(j))]
C=pd.DataFrame(chk,columns=['check','passed','rows']);save(C,'09_join_checks.csv');print(C.to_string())
st=full.groupby(['split','loan_status'],observed=True).size().rename('loans').reset_index();st['treatment']=st.loan_status.map(lambda x:'坏 bad=1' if x in('Charged Off','Default') else '好 bad=0' if x=='Fully Paid' else '未结清：不进入建模，只在 monitor 出现');save(st,'09_label_treatment.csv')
# ---- 三组旧数字：重新计算，并与旧表逐项比较
te=j[j.split=='test'];va=j[j.split=='valid'];y=te.bad.to_numpy();prof=lambda x:float((x.total_pymnt.astype(float)-x.funded_amnt.astype(float)).sum())/1e6
old3=pd.read_csv(RES/'03_performance.csv').set_index('model');old4=pd.read_csv(RES/'04_strategy_test.csv');old8=pd.read_csv(RES/'08_stronger_model.csv').set_index('model');oldfix=pd.read_csv(RES/'08_bad_rate_at_fixed_approval.csv');oldfix=oldfix[oldfix.model!='step-03 LightGBM']
FN='第08步 融合模型（训练+验证重训）' if 'blend' in [i for i in old8.index if i.startswith('FINAL')][0] else '第08步 最终模型（训练+验证重训）'
o=va.sort_values('p_lgbm');thr=o.p_lgbm.iloc[int(np.argmax((o.total_pymnt.astype(float)-o.funded_amnt).cumsum().to_numpy()))];keep=te.p_lgbm<=thr
q80=va.p_lgbm.quantile(.8);k80=te.p_lgbm<=q80
def g4(rule,m,c):return float(old4[(old4.rule==rule)&(old4.model==m)][c].iloc[0])
cut='Cut-off maximising validation profit';fin=[i for i in old8.index if i.startswith('FINAL')][0]
def top(p,a):
    o=np.argsort(p.to_numpy(),kind='stable')[:int(round(a*len(p)))];return te.iloc[o]
R=[('A','第03步 评分卡（只用训练期拟合）','2015 AUC',roc_auc_score(y,te.p_scorecard),old3.loc['Scorecard (17 variables)','auc_test'],'results/03_performance.csv'),
 ('A','第03步 LightGBM（只用训练期拟合）','2015 AUC',roc_auc_score(y,te.p_lgbm),old3.loc['LightGBM','auc_test'],'results/03_performance.csv'),
 ('B','第04步 第03步LightGBM+验证期利润最大切分点','通过率',keep.mean(),g4(cut,'LightGBM','approval_rate'),'results/04_strategy_test.csv'),
 ('B','同上','净回款增量（百万美元，对照=全部放款）',prof(te[keep])-prof(te),g4(cut,'LightGBM','profit_vs_approve_all_musd'),'results/04_strategy_test.csv'),
 ('B','第04步 验证期80%分位阈值','2015 实际通过率',k80.mean(),g4('Approve the safest 80%','LightGBM','approval_rate'),'results/04_strategy_test.csv'),
 ('B','第04步 验证期80%分位阈值','净回款（百万美元）',prof(te[k80]),g4('Approve the safest 80%','LightGBM','profit_musd'),'results/04_strategy_test.csv'),
 ('C',FN,'2015 AUC',roc_auc_score(y,te.p_final),old8.loc[fin,'auc_test'],'results/08_stronger_model.csv'),
 ('C',FN,'2015 KS',ks(y,te.p_final),old8.loc[fin,'ks_test'],'results/08_stronger_model.csv'),
 ('C','第08步 测试期内恰好通过80%（事后分位）','坏账率',top(te.p_final,.8).bad.mean(),oldfix[oldfix.approve==.8].bad_rate.iloc[0],'results/08_bad_rate_at_fixed_approval.csv'),
 ('C','第08步 测试期内恰好通过80%（事后分位）','净回款（百万美元）',prof(top(te.p_final,.8)),oldfix[oldfix.approve==.8].profit_musd.iloc[0],'results/08_bad_rate_at_fixed_approval.csv')]
R=pd.DataFrame(R,columns=['group','model_and_rule','metric','recomputed_now','old_table_value','source']);R['abs_diff']=(R.recomputed_now-R.old_table_value).abs();R['status']=np.where(R.abs_diff<1e-3,'一致（旧结果复核）','不一致，需解释');_alt=prof(te[te.p_final<=np.quantile(te.p_final,.8)])
R['explanation']='';i=R.index[-1];R.loc[i,'explanation']=f'第 08 步放行“预测概率不高于该模型自己的 80% 分位数”的贷款，这里取 round(0.8n) 笔，相差 1 笔；按第 08 步的笔数重算得 {_alt:.5f}，与旧表一致'
if abs(_alt-R.old_table_value[i])<1e-3:R.loc[i,'status']='一致（笔数取整差 1 笔，已解释）'
R['sample']=f'2015 年放款 {len(te):,} 笔'
save(R,'09_number_sources.csv');pd.set_option('display.width',250);print(R.drop(columns=['sample']).round(5).to_string())
print('B 组的收益只属于第03步 LightGBM + 验证期阈值；C 组没有在同一规则下算过利润，两者不能拼接。')
# ---- 字段审计
F=(WORK/'features.txt').read_text().split()+CATEGORICAL;raw=pq.ParquetFile(sorted((WORK/'accepted_2007_to_2018Q4').glob('*.parquet'))[0]).schema.names
a=[('放款后字段进入特征',sorted(set(F)&set(POST_ORIGINATION))),('最新征信字段（last_fico*、last_credit_pull_d）进入特征',[x for x in F if x.startswith('last_')]),('平台评级/定价字段进入特征',sorted(set(F)&set(LENDER_OUTPUT))),
   ('原始表中未被归类、也未进入特征的字段',sorted(set(raw)-set(F)-set(POST_ORIGINATION)-set(LENDER_OUTPUT)-{'id'}))]
A=pd.DataFrame([dict(check=k,n=len(v),fields=' '.join(v)) for k,v in a]);save(A,'09_field_audit.csv');print(A[['check','n']].to_string())
assert all(len(v)==0 for k,v in a[:3])
# ---- 标签成熟时间线：在某个决策日，某批贷款的最终结果是否已全部可知（36 期 + 核销滞后）
lag=CFG['scenario_months_to_chargeoff'];rows=[]
for name,a0,b0 in (('train','2013-01','2014-06'),('valid','2014-07','2014-12'),('test','2015-01','2015-12')):
    e=pd.Period(b0)+36;rows.append(dict(split=name,issued_from=a0,issued_to=b0,last_contract_maturity=str(e),all_labels_known_by=str(e+lag+1),labels_known_at_2015_01='否' if e>pd.Period('2015-01') else '是'))
T=pd.DataFrame(rows);save(T,'09_label_maturity.csv');print(T.to_string())
d=full[full.split.isin(['train','valid','test'])].copy();m=pd.PeriodIndex(d.month,freq='M')
known=(m.year-2015)*12+m.month-1+d.mob_last_pymnt.fillna(0)+np.where(d.bad==1,lag+1,0);d['known']=known<0   # 以最后还款月（坏账再加核销滞后）近似结果可知日
z=d[d.split!='test'].groupby('split').agg(loans=('known','size'),share_label_known_at_2015_01=('known','mean'));z['bad_rate_all']=d.groupby('split').bad.mean();z['bad_rate_among_known']=d[d.known].groupby('split').bad.mean();save(z.reset_index(),'09_label_known_share.csv');print(z.round(4).to_string())
print('结论：按放款月切分是“回顾性跨期比较”，不是 2015 年 1 月当时能做出来的模型。严格按时点的检验见第 11 步。')
