"""Step 01: read the two raw files in chunks and save compact parquet parts. Resumable: rerun to continue.
Accepted loans: all columns are kept here; which ones a model may use is decided in step 02.
Rejected applications: all nine columns."""
import sys,time
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import WORK,raw_file
T0=time.time();BUDGET=float(sys.argv[1]) if len(sys.argv)>1 else 1e9
def pct(s):return pd.to_numeric(s.astype(str).str.rstrip('%'),errors='coerce')
def emp(s):
    s=s.astype(str).str.strip();o=pd.to_numeric(s.str.extract(r'(\d+)')[0],errors='coerce');o[s.str.startswith('<')]=0.;return o.astype('float32')
def run(stem,chunk,fix):
    out=WORK/stem;out.mkdir(exist_ok=True);n=0
    for i,c in enumerate(pd.read_csv(raw_file(stem),chunksize=chunk,low_memory=False)):
        f=out/f'part_{i:03d}.parquet';n+=len(c)
        if f.exists():continue
        if time.time()-T0>BUDGET:print('PAUSE',stem,i,flush=True);sys.exit(0)
        c=fix(c)
        for k in c.columns:
            if c[k].dtype=='float64':c[k]=c[k].astype('float32')
            elif c[k].dtype==object:c[k]=c[k].astype('string')
        c.to_parquet(f,index=False);print(stem,i,len(c),round(time.time()-T0),flush=True)
    print(stem,'rows read',n,flush=True)
def fix_acc(c):
    c=c[pd.to_numeric(c.loan_amnt,errors='coerce').notna()].copy()        # the file ends with two summary lines
    c['issue_d']=pd.to_datetime(c.issue_d,format='%b-%Y');c['earliest_cr_line']=pd.to_datetime(c.earliest_cr_line,format='%b-%Y',errors='coerce')
    c['last_pymnt_d']=pd.to_datetime(c.last_pymnt_d,format='%b-%Y',errors='coerce')
    c['term']=pd.to_numeric(c.term.astype(str).str.extract(r'(\d+)')[0]).astype('float32');c['emp_length']=emp(c.emp_length)
    for k in ('int_rate','revol_util'):
        if c[k].dtype==object:c[k]=pct(c[k])
    return c.drop(columns=['url','desc','emp_title','title','member_id'],errors='ignore')
def fix_rej(c):
    c=c.rename(columns={'Amount Requested':'loan_amnt','Application Date':'app_d','Loan Title':'title','Risk_Score':'risk_score','Debt-To-Income Ratio':'dti','Zip Code':'zip3','State':'state','Employment Length':'emp_length','Policy Code':'policy_code'})
    c['app_d']=pd.to_datetime(c.app_d,errors='coerce');c['dti']=pct(c.dti).astype('float32');c['emp_length']=emp(c.emp_length);return c.drop(columns=['title'])
run('accepted_2007_to_2018Q4',200000,fix_acc);run('rejected_2007_to_2018Q4',2000000,fix_rej);print('ALL_DONE',round(time.time()-T0))
