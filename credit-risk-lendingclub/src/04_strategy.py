"""Step 04: from score to decision. Realised profit of a loan = total payments received - amount funded (no discounting, no servicing cost).
Cut-offs are chosen on the validation window and then applied unchanged to the 2015 test loans.
All loans here were approved by the lender, so the analysis can only say which approved loans should have been declined
(swap-outs); it cannot value applicants the lender turned down."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import *
s=pd.read_parquet(WORK/'scores.parquet');s=s[s.split.isin(['train','valid','test'])].copy()
s['profit']=s.total_pymnt-s.funded_amnt
s['sub']=pd.Categorical(s.sub_grade,categories=sorted(s.sub_grade.dropna().unique()),ordered=True).codes.astype(float)
tr,va,te=(s[s.split==k] for k in ('train','valid','test'))
lgd=float((-tr.profit[tr.bad==1]/tr.funded_amnt[tr.bad==1]).mean());gain=float((tr.profit[tr.bad==0]/tr.funded_amnt[tr.bad==0]).mean())
# loss given bad and, per sub-grade, the return earned on a loan that repays (training window only)
gain_sg=(tr[tr.bad==0].assign(r=lambda x:x.profit/x.funded_amnt).groupby('sub_grade').r.mean())
RISK={'FICO only':-s.fico,'Lender sub-grade':s['sub'],'Scorecard':s.p_scorecard,'LightGBM':s.p_lgbm}
def summary(x,keep):
    a=x[keep];return dict(approval_rate=keep.mean(),loans=int(keep.sum()),bad_rate=a.bad.mean(),profit_musd=a.profit.sum()/1e6,return_on_funded=a.profit.sum()/a.funded_amnt.sum())
rows=[dict(rule='Approve all (what the lender did)',model='-',**summary(te,pd.Series(True,index=te.index)))];curve=[]
for name,r in RISK.items():
    rv,rt=r[va.index],r[te.index]
    # (a) the cut-off that maximises validation profit
    o=rv.sort_values();cum=va.profit[o.index].cumsum();thr=o.iloc[int(np.argmax(cum.to_numpy()))]
    rows.append(dict(rule='Cut-off maximising validation profit',model=name,**summary(te,rt<=thr)))
    # (b) fixed approval rates, thresholds from validation quantiles
    for a in (.9,.8,.7,.6,.5):rows.append(dict(rule=f'Approve the safest {int(a*100)}%',model=name,**summary(te,rt<=rv.quantile(a))))
    ot=rt.sort_values();n=len(ot);cp=te.profit[ot.index].cumsum().to_numpy();cb=te.bad[ot.index].cumsum().to_numpy()
    for a in np.arange(.3,1.0001,.01):
        k=int(round(a*n));curve.append(dict(model=name,approval_rate=a,profit_musd=cp[k-1]/1e6,bad_rate=cb[k-1]/k))
# (c) price-aware rule: approve when the expected return is positive, E = (1-PD) * return_if_repaid(sub-grade) - PD * LGD
for name,p in (('Scorecard',s.p_scorecard),('LightGBM',s.p_lgbm)):
    ev=(1-p)*s.sub_grade.map(gain_sg).fillna(gain)-p*lgd
    for m in (0.,.01,.02):rows.append(dict(rule=f'Expected return > {int(m*100)}% (PD, price and LGD)',model=name,**summary(te,ev[te.index]>m)))
out=pd.DataFrame(rows);base=out.profit_musd.iloc[0];out['profit_vs_approve_all_musd']=out.profit_musd-base;out.to_csv(RES/'04_strategy_test.csv',index=False);pd.DataFrame(curve).to_csv(RES/'04_profit_curve_test.csv',index=False)
g=te.groupby(te.sub_grade.str[0]).agg(loans=('bad','size'),bad_rate=('bad','mean'),int_rate=('int_rate','mean'),return_on_funded=('profit',lambda x:x.sum()/te.funded_amnt[x.index].sum()));g.to_csv(RES/'04_by_grade_test.csv')
pd.Series(dict(lgd_train=lgd,return_if_repaid_train=gain)).to_csv(RES/'04_inputs.csv');print('LGD',round(lgd,3),'return if repaid',round(gain,3));print(g.round(3).to_string())
pd.set_option('display.width',250);print(out[out.rule.str.contains('all|maximising|80%|Expected return > 0%')].round(4).to_string())
