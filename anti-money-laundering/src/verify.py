# -*- coding: utf-8 -*-
"""逐条核验：报告里的每个事实、引用、金额和汇总都要能在本案工具返回的证据里找到。
不通过的条目被移除并计数，报告降级；文字里出现证据中没有的金额或交易号，该句记为无依据。"""
import re

FIELDS = ("time", "from_account", "to_account", "amount_paid", "currency_paid", "amount_received", "currency_received", "payment_format")
ID = re.compile(r"\b[A-Za-z][\w]*(?:-Small)?-\d+\b")
DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2})?")
ACCT = re.compile(r"[0-9A-Za-z]+\|[0-9A-Za-z]+")
NUM = re.compile(r"(?<![\w.|\-:])\d[\d,]*(?:\.\d+)?(?![\w|:])")


def close(a, b):
    try:
        return abs(float(a) - float(b)) <= max(0.01, 1e-6 * abs(float(b)))
    except (TypeError, ValueError):
        return False


def check_fact(f, seen):
    if not isinstance(f, dict):
        return "格式错误"
    e = seen.get(f.get("transaction_id"))
    if e is None:
        return "引用的交易号不在本案证据中"
    for k in FIELDS:
        if k in f and f[k] is not None:
            if (not close(f[k], e[k])) if k.startswith("amount") else str(f[k]) != str(e[k]):
                return f"字段 {k} 与证据不符"
    if "amount_paid" not in f and "amount_received" not in f:
        return "缺少金额"
    return None


def allowed_numbers(tools):
    s = set()
    def walk(o):
        if isinstance(o, dict):
            [walk(v) for v in o.values()]
        elif isinstance(o, (list, tuple)):
            [walk(v) for v in o]
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            s.add(round(float(o), 2))
    walk(list(tools.seen.values())); walk(tools.agg); walk(tools.expl)
    return s


def check_text(t, cited, tools, nums):
    """一句陈述合格的条件：至少引用一个有效交易号，或只使用汇总工具的数字；文字里的交易号和大于 31 的数字都有出处。"""
    bad = [c for c in cited if c not in tools.seen] + [c for c in ID.findall(t) if c not in tools.seen]
    if bad:
        return f"无效引用 {bad[0]}"
    t = ID.sub(" ", t)
    times = {e["time"] for e in tools.seen.values()} | {e["data_as_of"] for e in tools.seen.values()} | {a["first_seen_in_window"] for a in tools.agg}
    for m in DATE.findall(t):
        if not any(x and x.startswith(m.replace("T", " ")) for x in times):
            return f"时间 {m} 没有出处"
    acc = {e[k] for e in tools.seen.values() for k in ("from_account", "to_account")} | {a["account"] for a in tools.agg}
    for m in ACCT.findall(t):
        if m not in acc:
            return f"账户 {m} 没有出处"
    for m in NUM.findall(ACCT.sub(" ", DATE.sub(" ", t))):
        v = float(m.replace(",", ""))
        if v > 31 and not any(close(v, n) or abs(v - n) < .51 and v == round(n) for n in nums):
            return f"数字 {m} 没有出处"
    if not cited and not tools.agg:
        return "没有引用证据"
    return None


def normalise(rep):
    """大模型的输出格式不可靠：引用可能是嵌套列表、字典或数字。先统一成字符串列表，内容不做任何修补。"""
    def flat(o):
        if isinstance(o, (list, tuple)):
            return [x for v in o for x in flat(v)]
        if isinstance(o, dict):
            return flat(o.get("transaction_id", []))
        return [str(o)] if o not in (None, "") else []
    r = dict(rep)
    L = lambda k: rep.get(k) if isinstance(rep.get(k), list) else [rep[k]] if rep.get(k) else []
    r["reasons"] = [dict(text=str(x.get("text", "")), evidence=flat(x.get("evidence"))) if isinstance(x, dict) else dict(text=str(x), evidence=[]) for x in L("reasons")]
    r["facts"] = [dict(x, transaction_id=str(x.get("transaction_id"))) if isinstance(x, dict) else dict(transaction_id=str(x)) for x in L("facts")]
    r["paths"] = [flat(p) for p in (L("paths") if any(isinstance(p, (list, tuple)) for p in L("paths")) else [L("paths")]) if flat(p)]
    r["aggregates"] = [x for x in L("aggregates") if isinstance(x, dict)]
    for k in ("hypotheses", "alternative_explanations", "missing_information", "recommended_checks"):
        r[k] = [x if isinstance(x, str) else str(x) for x in L(k)]
    return r


def verify(rep, tools):
    """返回 (清理后的报告, 核验明细)。"""
    rep = normalise(rep)
    n = dict(facts=0, facts_ok=0, citations=0, citations_ok=0, statements=0, statements_unsupported=0, aggregates=0, aggregates_ok=0, issues=[])
    out = dict(rep)
    ok = []
    for f in rep.get("facts") or []:
        n["facts"] += 1; n["citations"] += 1
        e = check_fact(f, tools.seen)
        n["citations_ok"] += isinstance(f, dict) and f.get("transaction_id") in tools.seen
        if e:
            n["issues"].append(dict(where="facts", item=f, problem=e))
        else:
            n["facts_ok"] += 1; ok.append(f)
    out["facts"] = ok
    ok = []
    for g in rep.get("aggregates") or []:
        n["aggregates"] += 1
        m = isinstance(g, dict) and any(a["account"] == g.get("account") and a["direction"] == g.get("direction") and a["hours"] == g.get("hours") and any(b["currency"] == g.get("currency") and b["count"] == g.get("count") and close(g.get("total"), b["total"]) for b in a["by_currency"]) for a in tools.agg)
        if m:
            n["aggregates_ok"] += 1; ok.append(g)
        else:
            n["issues"].append(dict(where="aggregates", item=g, problem="汇总与程序计算不符，或跨币种相加"))
    out["aggregates"] = ok
    nums, ok = allowed_numbers(tools), []
    for r in rep.get("reasons") or []:
        n["statements"] += 1
        t, c = (r.get("text", ""), r.get("evidence") or []) if isinstance(r, dict) else (str(r), [])
        n["citations"] += len(c); n["citations_ok"] += sum(x in tools.seen for x in c)
        e = check_text(t, c, tools, nums)
        if e:
            n["statements_unsupported"] += 1
            n["issues"].append(dict(where="reasons", item=r, problem=e))
        else:
            ok.append(r)
    out["reasons"] = ok
    ok = []
    for p in rep.get("paths") or []:
        n["citations"] += len(p); g = sum(x in tools.seen for x in p); n["citations_ok"] += g
        (ok.append(p) if g == len(p) else n["issues"].append(dict(where="paths", item=p, problem="路径含无效交易号")))
    out["paths"] = ok
    if n["issues"]:
        out["status"] = "degraded" if out["facts"] and rep.get("status") != "insufficient_evidence" else "insufficient_evidence"
        out["verification_note"] = f"核验移除了 {len(n['issues'])} 处不符合证据的内容，结论已降级，请人工复核。"
    if not out["facts"]:
        out["status"] = "insufficient_evidence"
    return out, n
