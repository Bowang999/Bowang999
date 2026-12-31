"""Step 02: modelling table. One row per 36-month individual loan issued 2013-2018, with the split it belongs to,
the outcome (bad = charged off or default), application-time features and the cash flows used for profit."""
import sys,glob
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import *
import pyarrow.parquet as pq
files=sorted(glob.glob(str(WORK/'accepted_2007_to_2018Q4/*.parquet')))
NEED={'loan_status','last_pymnt_d','total_pymnt','recoveries'}|set(LENDER_OUTPUT)|set(NOT_USED)|set(CATEGORICAL)
cols=[c for c in pq.ParquetFile(files[0]).schema.names if c in NEED or not (c in POST_ORIGINATION or c.startswith('sec_app_'))]
parts=[];n0=0                                   # read part by part and filter at once: the full file does not fit in memory
for f in files:
    c=pd.read_parquet(f,columns=cols);n0+=len(c);parts.append(c[(c.term==TERM)&(c.application_type=='Individual')&(c.issue_d>='2013-01-01')])
a=pd.concat(parts,ignore_index=True);del parts;a['id']=a.id.astype(str);a['month']=a.issue_d.dt.to_period('M')
def within(w):return (a.month>=pd.Period(w[0]))&(a.month<=pd.Period(w[1]))
a['split']=np.select([within(TRAIN),within(VALID),within(TEST),within(MONITOR)],['train','valid','test','monitor'],'none')
bad=a.loan_status.isin(['Charged Off','Default']);good=a.loan_status.eq('Fully Paid')
a['bad']=np.where(bad,1.,np.where(good,0.,np.nan))
unres=a[a.split.isin(['train','valid','test'])&a.bad.isna()];print('unresolved loans dropped from train/valid/test:',unres.groupby('split').size().to_dict())
a=a[~(a.split.isin(['train','valid','test'])&a.bad.isna())]
# early default: charged off with the last payment within 12 months of issue (observable long before maturity; used for monitoring)
mob=(a.last_pymnt_d.dt.year-a.issue_d.dt.year)*12+(a.last_pymnt_d.dt.month-a.issue_d.dt.month)
a['mob_last_pymnt']=mob.astype('float32');a['early_bad']=(bad&(mob.fillna(0)<=12)).astype('float32')
a['fico']=a.fico_range_low;a['credit_hist_months']=((a.issue_d-a.earliest_cr_line).dt.days/30.44).astype('float32')
a['loan_to_income']=(a.loan_amnt/a.annual_inc.clip(lower=1)).astype('float32');a['revol_bal_to_income']=(a.revol_bal/a.annual_inc.clip(lower=1)).astype('float32')
drop=set(POST_ORIGINATION+LENDER_OUTPUT+NOT_USED)|{c for c in a if c.startswith(('sec_app_',))}|{'month','split','bad','early_bad','mob_last_pymnt'}
num=[c for c in a if c not in drop and c not in CATEGORICAL and a[c].dtype.kind=='f']
tr=a[a.split=='train'];miss=tr[num].isna().mean();# 'months since <event>' is empty when the event never happened, so emptiness is information there, not a data gap
feat=[c for c in num if (miss[c]<=MAX_MISSING or (c.startswith('mths_since') and miss[c]<.99)) and tr[c].nunique()>1]
rep=pd.DataFrame({'feature':num,'missing_in_train':miss.values,'used':[c in feat for c in num]});rep.to_csv(RES/'02_feature_availability.csv',index=False)
pd.DataFrame({'field':POST_ORIGINATION+LENDER_OUTPUT,'reason':['known only after funding']*len(POST_ORIGINATION)+['lender grade or price']*len(LENDER_OUTPUT)}).to_csv(RES/'02_excluded_fields.csv',index=False)
keep=['id','issue_d','month','split','bad','early_bad','mob_last_pymnt','loan_status','grade','sub_grade','int_rate','funded_amnt','total_pymnt','recoveries']+feat+CATEGORICAL
a['month']=a.month.astype(str);a[keep].to_parquet(WORK/'model_data.parquet',index=False);(WORK/'features.txt').write_text('\n'.join(feat))
s=a.groupby('split').agg(loans=('id','size'),bad_rate=('bad','mean'),early_bad_rate=('early_bad','mean'),first=('month','min'),last=('month','max'));s.to_csv(RES/'02_sample.csv');print(s.to_string())
print('raw rows',n0,'| numeric candidates',len(num),'| used',len(feat),'| dropped for missingness:',[c for c in num if c not in feat])
