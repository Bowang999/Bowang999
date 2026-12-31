"""Paths and the choices fixed before any model was fitted. Nothing else in the project is machine-specific."""
import json
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
# where things live: environment variable > configs/local.json (stays on this machine) > the default folder. Relative paths start here.
_f = ROOT / 'configs' / 'local.json'
_local = json.loads(_f.read_text(encoding='utf-8')) if _f.exists() else {}
def _place(env, key, default): return (ROOT / Path(os.environ.get(env) or _local.get(key) or default).expanduser()).resolve()
RAW = _place('CREDIT_DATA_DIR', 'data_dir', 'data/raw')
WORK = _place('CREDIT_WORK_DIR', 'work_dir', 'work')          # intermediate files (can be deleted and rebuilt)
RES = _place('CREDIT_RESULTS_DIR', 'results_dir', 'results')  # tables and figures
for d in (WORK, RES): d.mkdir(parents=True, exist_ok=True)

def raw_file(stem):
    """Finds accepted_/rejected_2007_to_2018Q4 as .csv or .csv.gz, also inside the folder Kaggle's zip creates."""
    hits = [f for f in RAW.rglob('*') if f.is_file() and f.name.lower().startswith(stem.lower()) and f.name.lower().endswith(('.csv', '.csv.gz'))]
    assert hits, f'{stem}: file not found under {RAW}. Download it as described in README.md, or point CREDIT_DATA_DIR at the folder'
    return sorted(hits, key=lambda f: f.name.lower().endswith('.gz'))[0]   # prefer the plain csv (faster to read)

# ---- sample and split, fixed on 2026-12-10 after checking field availability and before fitting any model
TERM = 36                                    # main sample: 36-month loans, individual applications
TRAIN = ('2013-01', '2014-06')               # issue months, inclusive
VALID = ('2014-07', '2014-12')               # used for binning choices, feature selection and hyper-parameters
TEST = ('2015-01', '2015-12')                # out-of-time; evaluated once
MONITOR = ('2016-01', '2018-12')             # scored for drift only: these loans had not all matured when the data end (2019-03)
# Every 36-month loan issued by 2015-12 had reached maturity by 2018-12, so the outcome of train/valid/test loans is final.
# The extended credit-bureau fields start in mid-2012, which is why training starts in 2013.
REJECT_WINDOW = ('2012-01', '2013-10')       # rejected applications report a FICO score only until Oct 2013 (Vantage afterwards)
MAX_MISSING = 0.50                           # a feature is dropped if more than half of the training rows lack it

# fields that only exist after the loan was funded: never used as model inputs
POST_ORIGINATION = ['loan_status','pymnt_plan','out_prncp','out_prncp_inv','total_pymnt','total_pymnt_inv','total_rec_prncp','total_rec_int',
    'total_rec_late_fee','recoveries','collection_recovery_fee','last_pymnt_d','last_pymnt_amnt','next_pymnt_d','last_credit_pull_d',
    'last_fico_range_high','last_fico_range_low','hardship_flag','hardship_type','hardship_reason','hardship_status','deferral_term',
    'hardship_amount','hardship_start_date','hardship_end_date','payment_plan_start_date','hardship_length','hardship_dpd','hardship_loan_status',
    'orig_projected_additional_accrued_interest','hardship_payoff_balance_amount','hardship_last_payment_amount','debt_settlement_flag',
    'debt_settlement_flag_date','settlement_status','settlement_date','settlement_amount','settlement_percentage','settlement_term']
# the lender's own risk grade and the price derived from it: kept out of the model and used only as a benchmark and for profit
LENDER_OUTPUT = ['grade','sub_grade','int_rate','installment','funded_amnt','funded_amnt_inv','initial_list_status','disbursement_method']
# identifiers, geography and fields outside the sample definition
NOT_USED = ['fico_range_low','id','issue_d','term','policy_code','application_type','zip_code','addr_state','earliest_cr_line','fico_range_high',
    'annual_inc_joint','dti_joint','verification_status_joint','revol_bal_joint']
CATEGORICAL = ['home_ownership','verification_status','purpose']
