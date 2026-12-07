"""精读 Agent 回归评测：对一组文献 × 问题跑 /api/agents/reading，记录质量与成本指标。

用法（后端需已启动）：
    python scripts/eval_reading_agent.py --name baseline            # 跑全部用例，写入 eval_results/
    python scripts/eval_reading_agent.py --name v2 --base baseline  # 跑完并与基线逐用例对比
    python scripts/eval_reading_agent.py --only ddpm,attention       # 只跑部分文献

指标：
    requested  用户点名的小节/附录在索引里是否存在、是否被证据覆盖（核心质量指标）
    evidence   核验通过的证据数、模块覆盖
    cost       耗时、步数、读取字符数
    friction   退回次数（按类别）、无效输出、是否触发回退
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "scripts" / "eval_reading_cases.json"
RESULTS = ROOT / "eval_results"
API = "http://127.0.0.1:8000/api/agents/reading"
CATEGORIES = ("contributions", "method", "experiments", "limitations")
SECTION_NUMBER_RE = re.compile(r"\b\d{1,2}(?:\.\d{1,2})+\b")
# 刻意独立于 app.services.reading_agent_gates 实现：闸门若把目标解析错，这里能对照出来。
LABEL_RE = re.compile(r"\s*([IVXLC]{1,5}\.?\b|[A-Za-z](?:\.\d+)*|\d+(?:\.\d+)*)\b")


def title_label(section: dict) -> str:
    """只看标题自带的编号；没有时返回空串。"""
    match = LABEL_RE.match(str(section.get("section_title") or ""))
    return match.group(1).rstrip(".") if match else ""


def section_label(section: dict) -> str:
    """标题自带的编号（3.4 / A.1 / III）优先，其次是索引自带的序号。"""
    return title_label(section) or str(section.get("section_number") or "").strip()


def appendix_section_ids(sections: list[dict]) -> set[str]:
    """附录 = 标题含 appendix/附录，或字母标签且排在最后一个数字编号章节之后。"""
    body = [section for section in sections if not section.get("is_noise_section")]
    found = {
        section["section_id"]
        for section in body
        if any(
            key in str(section.get("section_title") or "").lower() for key in ("appendix", "附录")
        )
    }
    numbered = [
        i for i, section in enumerate(body) if re.match(r"^\d+(?:\.\d+)*$", title_label(section))
    ]
    if numbered:
        for section in body[max(numbered) + 1 :]:
            if re.match(r"^[A-Z](?:\.\d+)*$", title_label(section)):
                found.add(section["section_id"])
    return found


def parse_targets(question: str) -> list[tuple[str, str]]:
    """(kind, label)：kind=section 时 label 是编号；kind=appendix。"""
    targets: list[tuple[str, str]] = [
        ("section", number) for number in SECTION_NUMBER_RE.findall(question)
    ]
    if "附录" in question or "appendix" in question.lower():
        targets.append(("appendix", "附录"))
    return list(dict.fromkeys(targets))


def evaluate(result: dict, question: str, elapsed: float) -> dict:
    outline_sections = (result.get("outline") or {}).get("sections") or []
    notes = [item for values in (result.get("notes") or {}).values() for item in values]
    labels = {
        section_label(section)
        for section in outline_sections
        if not section.get("is_noise_section")
    }
    appendix_ids = appendix_section_ids(outline_sections)
    appendix_exists = bool(appendix_ids)
    note_labels = {section_label(note) for note in notes}
    appendix_covered = any(note.get("section_id") in appendix_ids for note in notes)

    requested = []
    for kind, label in parse_targets(question):
        if kind == "appendix":
            exists, covered = appendix_exists, appendix_covered
        else:
            exists, covered = label in labels, label in note_labels
        requested.append({"kind": kind, "label": label, "exists": exists, "covered": covered})
    verifiable = [item for item in requested if item["exists"]]

    trace = result.get("trace") or []
    verify = next((item for item in trace if item.get("action") == "verify_quotes"), {})
    rejects: dict[str, int] = {}
    for item in trace:
        if item.get("action") == "reject_final":
            rejects[item.get("kind") or "?"] = rejects.get(item.get("kind") or "?", 0) + 1
    budget = result.get("budget") or {}
    invalid = sum(1 for item in trace if item.get("action") == "invalid_output")

    return {
        "elapsed_s": round(elapsed, 1),
        "mode": result.get("mode"),
        "status": result.get("status"),
        "fallback": bool(result.get("fallback_reason")),
        "cached": bool(result.get("cached")),
        "steps": int(budget.get("steps") or 0),
        "max_steps": int(budget.get("max_steps") or 0),
        "sections_read": len(result.get("sections_read") or []),
        "seeded_sections": len(
            next(
                (
                    item.get("sections") or []
                    for item in trace
                    if item.get("action") == "memory_seed"
                ),
                [],
            )
        ),
        "chars_read": (
            int(budget.get("chars_read"))
            if "chars_read" in budget
            else (
                int(budget.get("char_budget", 30000)) - int(budget.get("remaining") or 0)
                if "remaining" in budget and result.get("engine") == "agent"
                else 0
            )
        ),
        "evidence": int(result.get("evidence_count") or 0),
        "coverage_ratio": float(result.get("coverage_ratio") or 0),
        "missing_notes": list(result.get("missing_notes") or []),
        "verified": int(verify.get("verified") or 0),
        "unverified": int(verify.get("unverified") or 0),
        "corrected": int(verify.get("corrected") or 0),
        "rejects": sum(rejects.values()),
        "reject_kinds": rejects,
        "invalid_outputs": invalid,
        "requested": requested,
        "requested_covered": f"{sum(1 for item in verifiable if item['covered'])}/{len(verifiable)}",
        "requested_missing_targets": [item["label"] for item in requested if not item["exists"]],
        "summary_chars": {
            category: len(((result.get("summaries") or {}).get(category) or {}).get("text") or "")
            for category in CATEGORIES
        },
    }


def run_case(
    doc_id: str, question: str, mode: str, timeout: int, reuse_memory: bool = False
) -> tuple[dict | None, float, str]:
    body = json.dumps(
        {
            "doc_id": doc_id,
            "question": question,
            "summarize": True,
            "engine": "agent",
            "mode": mode,
            "use_cache": False,
            "reuse_memory": reuse_memory,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        API, data=body, headers={"Content-Type": "application/json; charset=utf-8"}
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8")), time.perf_counter() - start, ""
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        return None, time.perf_counter() - start, f"HTTP {exc.code}: {detail}"
    except Exception as exc:  # 超时 / 连接错误
        return None, time.perf_counter() - start, f"{type(exc).__name__}: {exc}"[:300]


def aggregate(cases: list[dict]) -> dict:
    done = [case for case in cases if case.get("metrics")]
    if not done:
        return {}
    elapsed = [case["metrics"]["elapsed_s"] for case in done]
    covered = []
    for case in done:
        hit, total = case["metrics"]["requested_covered"].split("/")
        if int(total):
            covered.append(int(hit) / int(total))

    def mean(key: str) -> float:
        return round(statistics.fmean(case["metrics"][key] for case in done), 2)

    return {
        "cases": len(done),
        "errors": len(cases) - len(done),
        "elapsed_mean": round(statistics.fmean(elapsed), 1),
        "elapsed_median": round(statistics.median(elapsed), 1),
        "elapsed_max": max(elapsed),
        "steps_mean": mean("steps"),
        "evidence_mean": mean("evidence"),
        "coverage_ratio_mean": mean("coverage_ratio"),
        "requested_coverage_mean": round(statistics.fmean(covered), 3) if covered else None,
        "rejects_total": sum(case["metrics"]["rejects"] for case in done),
        "invalid_outputs_total": sum(case["metrics"]["invalid_outputs"] for case in done),
        "fallbacks": sum(1 for case in done if case["metrics"]["fallback"]),
        "complete": sum(1 for case in done if case["metrics"]["status"] == "complete"),
    }


def print_report(report: dict, base: dict | None) -> None:
    print(f"\n== {report['name']}  ({report['started_at']})")
    header = f"{'case':18s}{'s':>6s}{'steps':>6s}{'evd':>5s}{'cov':>5s}{'req':>7s}{'rej':>4s}{'inv':>4s} mode  status"
    print(header)
    for case in report["cases"]:
        metrics = case.get("metrics")
        if not metrics:
            print(f"{case['id']:18s}  ERROR {case.get('error')}")
            continue
        line = (
            f"{case['id']:18s}{metrics['elapsed_s']:6.1f}{metrics['steps']:6d}{metrics['evidence']:5d}"
            f"{metrics['coverage_ratio']:5.2f}{metrics['requested_covered']:>7s}"
            f"{metrics['rejects']:4d}{metrics['invalid_outputs']:4d}"
            f" {metrics['mode'] or '-':5s}{metrics['status'] or '-':11s}"
        )
        if metrics["fallback"]:
            line += " FALLBACK"
        if base:
            prev = base["by_id"].get(case["id"])
            if prev and prev.get("metrics"):
                pm = prev["metrics"]
                line += (
                    f"  | Δ {metrics['elapsed_s'] - pm['elapsed_s']:+.1f}s"
                    f" {metrics['steps'] - pm['steps']:+d}步"
                    f" evd{metrics['evidence'] - pm['evidence']:+d}"
                    f" req {pm['requested_covered']}→{metrics['requested_covered']}"
                )
        print(line)
    for key, value in report["aggregate"].items():
        if key in {"cases", "errors"}:
            continue
        base_value = ""
        if base and base.get("aggregate") and key in base["aggregate"]:
            old = base["aggregate"][key]
            if isinstance(old, (int, float)) and old is not None and value is not None:
                base_value = f"  (基线 {old})"
        print(f"  {key:24s}{value}{base_value}")
    missing = sorted(
        {
            label
            for case in report["cases"]
            if case.get("metrics")
            for label in case["metrics"]["requested_missing_targets"]
        }
    )
    if missing:
        print(f"  ⚠ 点名目标在索引里不存在（用例需修正）: {missing}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--name", default=time.strftime("%Y%m%d_%H%M%S"), help="结果文件名")
    parser.add_argument("--base", default="", help="对比的基线结果名（eval_results 下）")
    parser.add_argument("--only", default="", help="只跑这些文献 key，逗号分隔")
    parser.add_argument(
        "--kind", default="", choices=["", "general", "pointed"], help="只跑一类问题"
    )
    parser.add_argument("--mode", default="auto", help="agent 模式（auto/full/tool）")
    parser.add_argument("--timeout", type=int, default=600, help="单用例超时（秒）")
    parser.add_argument(
        "--memory",
        action="store_true",
        help="允许带入同一文献此前精读的摘录（追问场景）；默认关闭，按冷启动评测",
    )
    args = parser.parse_args()

    papers = json.loads(CASES.read_text(encoding="utf-8"))
    only = {item.strip() for item in args.only.split(",") if item.strip()}
    papers = [paper for paper in papers if not only or paper["key"] in only]

    base = None
    if args.base:
        base = json.loads((RESULTS / f"reading_agent_{args.base}.json").read_text(encoding="utf-8"))
        base = {
            "aggregate": base["aggregate"],
            "by_id": {case["id"]: case for case in base["cases"]},
        }

    cases: list[dict] = []
    for paper in papers:
        for item in paper["questions"]:
            if args.kind and item["kind"] != args.kind:
                continue
            print(f"[{len(cases) + 1}] {item['id']} …", end="", flush=True)
            result, elapsed, error = run_case(
                paper["doc_id"], item["question"], args.mode, args.timeout, args.memory
            )
            metrics = evaluate(result, item["question"], elapsed) if result else None
            cases.append(
                {
                    "id": item["id"],
                    "paper": paper["paper"],
                    "paper_type": paper["type"],
                    "kind": item["kind"],
                    "question": item["question"],
                    "metrics": metrics,
                    "error": error,
                    "result": result,
                }
            )
            if metrics:
                print(
                    f" {metrics['elapsed_s']}s, {metrics['steps']} 步, {metrics['evidence']} 证据, "
                    f"点名 {metrics['requested_covered']}, {metrics['status']}"
                )
            else:
                print(f" 失败: {error}")

    report = {
        "name": args.name,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": args.mode,
        "aggregate": aggregate(cases),
        "cases": cases,
    }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"reading_agent_{args.name}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report, base)
    print(f"\n写入 {out.relative_to(ROOT)}")
    return 0 if report["aggregate"].get("errors", 1) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
