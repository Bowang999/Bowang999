# -*- coding: utf-8 -*-
"""报告、README 里的主要数字必须和结果表一致：从表里重新算出文字，再到文档里找。只读 results/ 与 docs/，不需要原始数据。"""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
T = lambda n: pd.read_csv(ROOT / "results" / "fraud_v2" / f"{n}.csv")
MAIN, RAW, MLP = "LightGBM + 严格历史", "LightGBM 原始字段", "神经网络，无序列"
s3 = lambda v: f"{v:+.3f}".replace("-", "−")
m3 = lambda v: f"{v:.3f}".replace("-", "−")
usd = lambda v: f"{v:,.0f}"


def doc(name):
    return (ROOT / name).read_text(encoding="utf-8")


def need(name, items):
    text = doc(name)
    miss = [i for i in items if i not in text]
    assert not miss, f"{name} 里找不到：{miss}"


def test_seed_table():
    rows = []
    for r in T("12_seed_summary").itertuples():
        name = f"**{r.model}**" if r.model == MAIN else r.model
        ap = f"{r.test_ap_mean:.3f} ± {r.test_ap_sd:.3f}"
        diff = "—" if r.model == MAIN else f"{m3(r.ens_vs_main)}（{m3(r.lo95)} 至 {m3(r.hi95)}）"
        rows.append(f"| {name} | {f'**{ap}**' if r.model == MAIN else ap} | {r.test_ap_min:.3f}–{r.test_ap_max:.3f} | {r.p1_mean:.1%} | {r.ensemble_ap:.3f} | {diff} |")
    need("docs/研究报告.md", rows)


def test_seed_summary_matches_seeds():
    a, b = T("12_seeds").groupby("model").ap.agg(["mean", "std", "min", "max"]), T("12_seed_summary").set_index("model")
    for c, d in (("mean", "test_ap_mean"), ("std", "test_ap_sd"), ("min", "test_ap_min"), ("max", "test_ap_max")):
        assert (a[c] - b[d]).abs().max() < 1e-12


def test_history_groups():
    lab = {"没有 uid": "拼不出用户", "新 uid（无历史）": "新用户，没有历史", "历史 1-4 笔": "历史 1–4 笔", "历史 5 笔以上": "历史 5 笔以上", "历史 20 笔以上": "其中 20 笔以上"}
    g = T("12_history_groups")
    need("docs/研究报告.md", [f"| {lab[r.group]} | {r.n:,} | {r.ap_raw_mean:.3f} | {r.ap_history_mean:.3f} | {s3(r.gain_mean)} | {r.seeds_better} / {r.seeds} |" for r in g.itertuples() if r.group in lab])


def test_uid_rules_and_damage():
    lab = {"更粗：只用卡号+地址": "更粗：只用卡号 + 地址", "更细：再加 card2、card5、card6、邮箱": "更细：再加 4 个字段", "合并开卡日相差 1 天的 uid": "合并开卡日只差 1 天的 uid"}
    r_ = [r for r in T("11_uid_rules").itertuples() if r.uid_rule in lab]
    need("docs/研究报告.md", [f"| {lab[r.uid_rule]} | {r.n_uid:,} | {r.ap:.3f} | {m3(r.delta_ap_vs_current)}（" for r in r_])
    d = -T("11_uid_damage").delta_ap.min()
    for f in ("docs/研究报告.md", "docs/面试复习.md"):
        if (ROOT / f).exists():
            need(f, [f"{d:.4f}"])


def test_first_round_and_policy():
    a = T("07_ablation").query("segment=='test'").set_index("model")
    p = T("08_policy_comparison").set_index("policy")
    main, tier = p.cost_per_10k["按金额算期望成本（含人审）"], p.cost_per_10k["三档固定阈值"]
    need("docs/研究报告.md", [f"| {a.ap[m]:.3f} | {a.auc[m]:.3f} | {a.ks[m]:.3f} | {a['p@1%'][m]:.1%} / {a['r@1%'][m]:.1%} | {a['p@5%'][m]:.1%} / {a['r@5%'][m]:.1%} | {a['amt_r@5%'][m]:.1%} |" for m in ("L0", "Lold", "L1w", "L0k", "GRU20", "TFM20", "MLP", "IF")])
    for f in ("docs/研究报告.md", "README.md"):
        need(f, [usd(main), usd(tier), f"{a['p@1%']['L1']:.1%}"])
    need("docs/研究报告.md", [usd(tier - main)])


def test_policy_seeds():
    g, p = T("13_policy_seeds"), T("08_policy_comparison").set_index("policy").cost_per_10k
    need("docs/研究报告.md", [f"| {usd(r.tier_cost_per_10k)} | {usd(r.cost_policy_per_10k)} | {usd(r.saving_per_10k)} | {'**' * (r.seed == 42)}{r.saving_share:.1%}{'**' * (r.seed == 42)} | {usd(r.saving_lo95)} 至 {usd(r.saving_hi95)} | {r.days_cheaper} / {r.days} |" for r in g.itertuples()])
    m = g.set_index("seed").loc[42]                      # 种子 42 必须就是主结果
    assert abs(m.cost_policy_per_10k - p["按金额算期望成本（含人审）"]) < 1e-6 and abs(m.tier_cost_per_10k - p["三档固定阈值"]) < 1e-6
    for f in ("README.md", "docs/研究报告.md"):
        need(f, [f"{g.saving_share.min():.1%}", f"{g.saving_share.max():.1%}"])


def test_extra_checks_and_lock():
    E = ROOT / "results" / "fraud_extra"
    m, c, g = (pd.read_csv(E / f"{n}.csv") for n in ("14_summary", "14_comparison", "15_summary"))
    R = "docs/研究报告.md"
    need(R, [f"{r.ap_mean:.3f} ± {r.ap_sd:.3f} | {usd(r.cost_mean)} | {r.saving_min:.1%}–{r.saving_max:.1%} |" for r in m.itertuples()])
    pm = lambda v, f: ("−" if v < 0 else "+") + f(abs(v))
    k3 = lambda v: f"{v:.3f}"
    for i in (0, 2, 4):
        u, v = c.iloc[i], c.iloc[i + 1]
        lo = lambda z: usd(z).replace("-", "−")
        need(R, [f"| {pm(u.delta, k3)}（{pm(u.lo95, k3)} 至 {pm(u.hi95, k3)}） | {pm(v.delta, usd)}（{lo(v.lo95)} 至 {lo(v.hi95)}） | {u.verdict} |"])
    need(R, [f"| {r.group} | {r.n:,} | {r.fraud:,} | {r.fraud_rate:.1%} | {r.ap_mean:.3f} | {r.caught_mean:.1%}（{r.caught_lo95:.1%} 至 {r.caught_hi95:.1%}） | {r.caught_amount_mean:.1%} | {r.false_block_mean:.1%} |" for r in g.itertuples() if r.group != "全部"])
    import hashlib
    import json                                             # 锁定之后，方案和代码都没有改过
    L = json.loads((E / "LOCK.json").read_text(encoding="utf-8"))["sha256"]
    for f in ["docs/补充检验方案.md", "configs/fraud_v2.json"] + [f"src/{x}.py" for x in ("fraud_extra", "s14_label_delay", "s15_new_fraudsters", "fraud_lib", "fraud_policy", "s08_fraud_decision")]:
        assert hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == L[Path(f).name], f


@pytest.mark.parametrize("name", ["README.md", "docs/研究报告.md", "docs/面试复习.md", "docs/项目介绍与简历要点.md"])
def test_no_outdated_statements(name):
    if not (ROOT / name).exists():
        pytest.skip("公开版本不含这个文件")
    bad = [w for w in ("只有一个随机种子；", "没有做大规模调参", "也没有 GPU", "只试了一套结构", "历史特征提升 0.018", "0.701") if w in doc(name)]
    assert not bad, bad
