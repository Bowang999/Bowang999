"""Runs the project in order.   python run_all.py            everything (about 15-25 minutes; step 01 reads 3.4 GB of csv)
                                python run_all.py --from 03  start at a step
                                python run_all.py --only 04  one step
                                python run_all.py --list
                                python run_all.py --group decision   只跑 09-16（决策层升级，不碰 02-08 的结果）
                                python run_all.py --group baseline   只跑 01-08（原项目）
                                python run_all.py --smoke            09-16 的小样本端到端测试，写到 results/smoke_decision_v1
                                python run_all.py --data D:/somewhere --out new_results   数据和结果放在别处（也可用 --work 指定中间文件）
重跑 02-08 之前，会先把结果文件夹里的旧表和旧图备份到其中的 _baseline_snapshots/<时间>/。
第 08 步默认固定用融合模型（报告的主结果）。XGBoost 换系统会有小变化，按验证集重新选可能换成单个 LightGBM；想看重新选的结果用 --final auto。
Each step appends its full output to logs/<step>.log with start time, end time and exit code."""
import argparse,os,subprocess,sys,time,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent;LOG=ROOT/'logs';LOG.mkdir(exist_ok=True)
STEPS=[('01','read the raw files, save compact parquet parts','01_prepare.py'),('02','modelling table, splits, field exclusions','02_dataset.py'),
       ('03','scorecard and LightGBM, out-of-time evaluation','03_models.py'),('04','from score to decision: approval rate, bad rate, profit','04_strategy.py'),
       ('05','monitoring: PSI, vintage curves, early defaults','05_monitoring.py'),('06','reject inference','06_reject_inference.py'),('07','figures','07_figures.py'),
       ('08','stronger model: engineered features, XGBoost, blend, refit on train+validation','08_stronger_model.py'),
       ('09','决策层：旧结果对账、字段审计、标签成熟时间线','09_reconcile.py'),('10','决策层：干净版模型与概率校准','10_calibration.py'),('11','决策层：严格按时点的稳健性检验','11_point_in_time.py'),
       ('12','决策层：预期收益与四类放款策略的历史回放','12_decision.py'),('13','决策层：前沿、约束、敏感性、逐笔审批','13_frontier.py'),('14','决策层：定价与额度情景模拟','14_pricing_simulation.py'),
       ('15','决策层：同账龄监控','15_monitoring_v2.py'),('16','决策层：图与手算样例','16_report_figures.py')]
EXTRA=[('18','补充检验：2016 年 1–2 月新批次（只在 --only 18 时运行；先锁定，只算一次）','18_new_batch_2016.py')]
ap=argparse.ArgumentParser();ap.add_argument('--list',action='store_true');ap.add_argument('--from',dest='start');ap.add_argument('--only');ap.add_argument('--group',choices=['baseline','decision']);ap.add_argument('--smoke',action='store_true')
ap.add_argument('--data',help='原始 csv 所在文件夹');ap.add_argument('--work',help='中间文件夹');ap.add_argument('--out',help='结果文件夹');ap.add_argument('--final',choices=['blend','auto'],default='blend');a=ap.parse_args()
for _k,_v in (('CREDIT_DATA_DIR',a.data),('CREDIT_WORK_DIR',a.work),('CREDIT_RESULTS_DIR',a.out)):
    if _v:os.environ[_k]=str(Path(_v).expanduser().resolve())
os.environ.setdefault('CREDIT_FINAL',a.final)
from config import RES,WORK
ids=[s[0] for s in STEPS]
if a.list:
    for i,d,f in STEPS:print(i,f'src/{f:26s}',d)
    sys.exit(0)
if a.only=='18':STEPS=EXTRA
todo=[a.only] if a.only else ids[ids.index(a.start):] if a.start else ids
if a.group=='baseline':todo=[i for i in todo if i<='08']
if a.group=='decision' or a.smoke:todo=[i for i in todo if i>='09']
env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUTF8='1',PYTHONWARNINGS='ignore')
if a.smoke:env['CREDIT_SMOKE']='1';todo=[i for i in todo if i!='09']      # 09 是对全量旧表的对账，抽样没有意义
if any('02'<=i<='08' for i in todo):
    old=[f for f in RES.glob('*') if f.is_file()]
    if old:
        import shutil
        snap=RES/'_baseline_snapshots'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S');snap.mkdir(parents=True)
        for f in old:shutil.copy2(f,snap/f.name)
        print('旧结果已备份到',snap)
if '01' not in todo and '02' not in todo and not (WORK/'model_data.parquet').exists():sys.exit(f'{WORK} 里没有 model_data.parquet：请先从第 01 步跑起（python run_all.py --group baseline）')
for i,d,f in STEPS:
    if i not in todo:continue
    t=time.time();now=lambda:datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S');print(f'== {i}: {d}',flush=True)
    with open(LOG/f'{"smoke_" if a.smoke else ""}{i}.log','a',encoding='utf-8') as L:
        L.write(f'=== START {now()}  python src/{f}\n');L.flush()
        r=subprocess.run([sys.executable,str(ROOT/'src'/f)],cwd=str(ROOT),env=env,stdout=L,stderr=subprocess.STDOUT)
        L.write(f'=== END   {now()}  exit={r.returncode}  seconds={time.time()-t:.0f}\n')
    if r.returncode:sys.exit(f'step {i} failed; see logs/{i}.log, then continue with: python run_all.py --from {i}')
    print(f'   done in {time.time()-t:.0f} s',flush=True)
print('finished; tables and figures are in',RES)
