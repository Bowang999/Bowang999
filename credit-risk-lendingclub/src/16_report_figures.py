"""Step 16: 由第 09–15 步的结果表自动画图，并输出一个可以手算核对的完整样例。"""
import sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from decision_lib import *
from plot_style import *
R=lambda n:pd.read_csv(OUT/n);sv=lambda f,n:(f.tight_layout(),f.savefig(OUT/n),plt.close(f))
f,ax=plt.subplots(figsize=(11,3.6));flow(ax,[(0,0,'原始贷款','36 期、个人申请\n2013–2018',0),(1,0,'字段审计','剔除放款后字段\n与平台评级',0),(2,0,'PD 模型','2013.01–2014.06\n拟合',0),(3,0,'概率校准','2014Q3 拟合\n2014Q4 选择',0),(4,0,'预期收益','利率、损失、资金成本\n（成本为假设）',0),
 (4,1,'组合选择','每月预算 80%\n损失率上限',1),(3,1,'历史回放','2015 年 28.28 万笔\n计划 vs 实际',1),(2,1,'敏感性','预算、损失上限\n资金成本',1),(1,1,'定价情景','仅模拟\n不是实际收益',2),(0,1,'监控','同账龄早期坏账\nPSI 对照',2)]);sv(f,'fig4_flow.png')
g=R('12_plan_vs_actual_by_grade.csv');g=g[(g.segment=='test')&(g.group!='全部')];f,ax=plt.subplots(1,2,figsize=(10.5,3.9));x=np.arange(7)
for i,(k,n) in enumerate((('blind','计划：PD 模型不看价格'),('aware','计划：校准时加入报价利率'))):z=g[g.pd==k];ax[0].bar(x+(i-1)*.27,z.planned_net_econ_musd,.25,color=C[i],label=n);ax[1].plot(x,z.planned_loss_rate*100,color=C[i],marker='o',ms=5,label=n)
z=g[g.pd=='blind'];ax[0].bar(x+.27,z.actual_net_econ_musd,.25,color=C[2],label='2015 年实际回放');ax[1].plot(x,z.actual_loss_rate*100,color=C[2],marker='o',ms=5,label='2015 年实际回放');ax[0].axhline(0,color='#c2c2c2',lw=1)
for a in ax:a.set_xticks(x);a.set_xticklabels(z.group);a.set_xlabel('平台评级')
ax[0].set_ylabel('经济净收益（百万美元）');ax[0].set_title('D–G 级计划赚钱，实际亏损');ax[1].set_ylabel('净损失 / 放款额（%）');ax[1].set_title('评级越差，损失率低估越多');ax[1].legend();sv(f,'fig5_plan_vs_actual_by_grade.png')
c=R('12_pd_ranking_curve.csv');t=R('12_strategy_comparison.csv');t=t[t.segment=='2015 历史回放'];f,ax=plt.subplots(figsize=(7.6,4.6));ax.plot(c.bad_rate*100,c.net_econ_musd,color=C[0],label='②按 PD 排序，预算 30%–100%')
for n,l,col,dx,dy,ha in (('⓪','同预算随机',GRAY,8,-3,'left'),('① ','全部放款',GRAY,-8,-14,'right'),('② ','②按 PD，80% 预算',C[0],0,10,'center'),('③′','③′按预期净收益率',C[1],8,2,'left'),('④′','',C[2],0,0,'left')):
    r=t[t.strategy.str.startswith(n)].iloc[0];ax.scatter(r.bad_rate*100,r.net_econ_musd,s=60,color=col,zorder=3,edgecolor='white',lw=1.5)
    if l:ax.annotate(l+(' / ④′组合选择（几乎重合）' if n=='③′' else ''),(r.bad_rate*100,r.net_econ_musd),xytext=(dx,dy),textcoords='offset points',ha=ha,fontsize=9)
ax.set_xlim(4.8,18);ax.set_xlabel('放款贷款的实际坏账率（%）');ax.set_ylabel('经济净收益（百万美元，资金成本假设 4%）');ax.set_title('2015 年回放：坏账率继续下降，总收益反而减少');ax.legend(loc='lower left');sv(f,'fig6_risk_return.png')
v=R('10_calibration_views.csv');f,ax=plt.subplots(1,2,figsize=(10,3.9))
for i,(s,n) in enumerate((('p_blend_raw','未校准'),('p_blind','Platt 校准（2014Q3 拟合）'))):z=v[(v['view']=='decile')&(v.score==s)];ax[0].plot(z.predicted*100,z.actual*100,color=C[i],marker='o',ms=5,label=n)
ax[0].plot([0,35],[0,35],color=GRAY,lw=1,ls='--');ax[0].set_xlabel('预测坏账率（%）');ax[0].set_ylabel('实际坏账率（%）');ax[0].set_title('2015 年分十档：校准只补回一部分');ax[0].legend()
z=v[(v['view']=='quarter')&(v.score=='p_blind')];ax[1].plot(range(len(z)),z.predicted*100,color=C[1],marker='o',ms=5,label='校准后的预测');ax[1].plot(range(len(z)),z.actual*100,color=C[2],marker='o',ms=5,label='实际');ax[1].set_xticks(range(len(z)));ax[1].set_xticklabels(z.group,rotation=0,fontsize=8);ax[1].set_ylabel('坏账率（%）');ax[1].set_title('按放款季度：风险水平上移，校准过期');ax[1].legend();sv(f,'fig7_calibration.png')
F=R('13_frontier.csv');z=F[(F.budget_share==.8)&(F.strategy=='④′组合选择')];p=F[(F.budget_share==.8)&(F.strategy!='④′组合选择')].iloc[0];f,ax=plt.subplots(1,2,figsize=(10,3.9));ax[0].plot(z.loss_cap*100,z.planned_net_econ_musd,color=C[0],marker='o',ms=5,label='计划');ax[0].plot(z.loss_cap*100,z.net_econ_musd,color=C[2],marker='o',ms=5,label='实际回放');ax[0].axhline(p.net_econ_musd,color=GRAY,lw=1.2,ls='--');ax[0].text(z.loss_cap.max()*100,p.net_econ_musd+2,'②按 PD 排序（实际）',ha='right',color=MUTE,fontsize=9);ax[0].set_ylim(0,95);ax[0].set_xlabel('计划损失率上限（%）');ax[0].set_ylabel('经济净收益（百万美元）');ax[0].set_title('放松约束：计划收益升，实际收益降');ax[0].legend(loc='lower right')
ax[1].plot(z.loss_cap*100,z.planned_loss_rate*100,color=C[0],marker='o',ms=5,label='计划损失率');ax[1].plot(z.loss_cap*100,z.loss_rate*100,color=C[2],marker='o',ms=5,label='实际损失率');ax[1].plot(z.loss_cap*100,z.loss_cap*100,color=GRAY,lw=1,ls='--',label='上限');ax[1].set_xlabel('计划损失率上限（%）');ax[1].set_ylabel('净损失 / 放款额（%）');ax[1].set_title('计划全部达标，实际全部超限');ax[1].legend(loc='lower right');sv(f,'fig8_frontier.png')
m=R('15_monitoring_aligned.csv');f,ax=plt.subplots(1,2,figsize=(10,3.9));x=range(len(m));ax[0].plot(x,m.score_psi,color=C[0]);ax[0].axhline(.1,color=GRAY,lw=1,ls='--');ax[0].text(0,.103,'常用报警线 0.1',color=MUTE,fontsize=9);ax[0].set_ylim(0,.12);ax[0].set_ylabel('分数 PSI（对训练期）');ax[0].set_title('分数分布始终稳定')
ax[1].plot(x,m.early_bad*100,color=C[2],label='实际早期坏账率');ax[1].plot(x,m.expected_from_score*100,color=C[1],label='按训练期同分数推算');ax[1].set_ylim(3,7.4);ax[1].set_ylabel('放款后 12 个月内坏账（%）');ax[1].set_title('同样的分数，坏账率升高');ax[1].legend(loc='upper left')
for a in ax:a.set_xticks(list(x)[::3]);a.set_xticklabels(m.quarter[::3])
sv(f,'fig9_monitoring.png')
G=R('14_pricing_grid.csv');G=G[G.amount_mult==1];f,ax=plt.subplots(figsize=(7.4,4))
for i,(n,z) in enumerate(G.groupby('scenario',sort=False)):ax.plot(z.delta_rate_pp,z.sim_ev_per_application,color=C[i],marker='o',ms=5,label=n)
ax.axhline(0,color='#c2c2c2',lw=1);ax.set_xlabel('报价利率调整（百分点）');ax.set_ylabel('每个申请的模拟预期净收益（美元）');ax.set_title('情景模拟：该不该加价取决于客户和风险如何反应');ax.legend();sv(f,'fig10_pricing_simulated.png')
# ---- 手算样例：2015-06、金额 1 万美元、C 级中 id 最小的一笔（选取规则与结果无关）
d=pd.read_parquet(CACHE/'12_loans.parquet');z=d[(d.month=='2015-06')&(d.sub_grade.str[0]=='C')].copy();z=z[z.funded_amnt==10000] if (z.funded_amnt==10000).any() else z;r=z.sort_values('id').iloc[0]
raw=load_loans(['id','split','bad','int_rate','funded_amnt','total_pymnt','mob_last_pymnt'],splits=('train',));eco=EconModel().fit(add_cash(raw.astype({'funded_amnt':float,'int_rate':float})));e=eco.table.iloc[int(eco._bin([r.int_rate])[0])];A,p,c=r.funded_amnt,r.p_aware,CFG
inst=float(annuity(A,r.int_rate));ci=float(contractual_interest(r.int_rate));by=(1-p)*e.by_good+p*e.by_bad;q=eco.parts([p],[r.int_rate],[A]).iloc[0];L=[('贷款 id',r.id,''),('放款额 A',A,'美元'),('年利率',r.int_rate,'%'),('月供 = A·r/(1-(1+r)^-36)，r=年利率/1200',inst,'美元'),('合同利息/本金 = 36×月供/A - 1',ci,''),('校准后 PD',p,''),('正常贷款利息实现比例（训练期，该利率档）',e.good_ratio,''),('坏账净损失率（训练期，该利率档）',e.lgd_net,''),
 ('预期利息 = (1-PD)×实现比例×合同利息×A',q.exp_income,'美元'),('预期损失 = PD×净损失率×A',q.exp_loss,'美元'),('预期占用余额年数',by,'年'),('资金成本 = A×余额年数×4%（假设）',q.funding,'美元'),('服务费 = A×余额年数×0.5%（假设）',q.servicing,'美元'),('固定成本（假设）',q.fixed,'美元'),('预期净收益',q.ev,'美元'),('预期净收益率',q.ev/A,''),('事后：是否坏账',r.bad,''),('事后：历史口径净回款 = total_pymnt - A',r.net_hist,'美元'),('事后：经济净收益',r.net_econ,'美元'),('策略②是否放款',int(r.keep_1),''),('策略③′是否放款',int(r.keep_4),'')]
W=save(pd.DataFrame(L,columns=['item','value','unit']),'16_worked_example.csv');print(W.to_string());assert abs(q.exp_income-q.exp_loss-q.funding-q.servicing-q.fixed-q.ev)<1e-6
