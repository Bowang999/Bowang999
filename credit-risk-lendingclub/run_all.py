"""Runs the project in order.   python run_all.py            everything (about 15-25 minutes; step 01 reads 3.4 GB of csv)
                                python run_all.py --from 03  start at a step
                                python run_all.py --only 04  one step
                                python run_all.py --list
Each step appends its full output to logs/<step>.log with start time, end time and exit code."""
import argparse,subprocess,sys,time,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent;LOG=ROOT/'logs';LOG.mkdir(exist_ok=True)
STEPS=[('01','read the raw files, save compact parquet parts','01_prepare.py'),('02','modelling table, splits, field exclusions','02_dataset.py'),
       ('03','scorecard and LightGBM, out-of-time evaluation','03_models.py'),('04','from score to decision: approval rate, bad rate, profit','04_strategy.py'),
       ('05','monitoring: PSI, vintage curves, early defaults','05_monitoring.py'),('06','reject inference','06_reject_inference.py'),('07','figures','07_figures.py'),
       ('08','stronger model: engineered features, XGBoost, blend, refit on train+validation','08_stronger_model.py')]
ap=argparse.ArgumentParser();ap.add_argument('--list',action='store_true');ap.add_argument('--from',dest='start');ap.add_argument('--only');a=ap.parse_args()
ids=[s[0] for s in STEPS]
if a.list:
    for i,d,f in STEPS:print(i,f'src/{f:26s}',d)
    sys.exit(0)
todo=[a.only] if a.only else ids[ids.index(a.start):] if a.start else ids
for i,d,f in STEPS:
    if i not in todo:continue
    t=time.time();now=lambda:datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S');print(f'== {i}: {d}',flush=True)
    with open(LOG/f'{i}.log','a',encoding='utf-8') as L:
        L.write(f'=== START {now()}  python src/{f}\n');L.flush()
        r=subprocess.run([sys.executable,str(ROOT/'src'/f)],cwd=str(ROOT),stdout=L,stderr=subprocess.STDOUT)
        L.write(f'=== END   {now()}  exit={r.returncode}  seconds={time.time()-t:.0f}\n')
    if r.returncode:sys.exit(f'step {i} failed; see logs/{i}.log, then continue with: python run_all.py --from {i}')
    print(f'   done in {time.time()-t:.0f} s',flush=True)
print('finished; tables and figures are in results/')
