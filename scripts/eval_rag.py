r"""ChatSR 学术 RAG 自动化评测脚本（基于本地 10 篇经典论文）。

默认仅测检索召回与排序质量（零 LLM 费用，数秒完成）：
    .\.venv\Scripts\python.exe scripts\eval_rag.py

开启端到端问答质量与自包含检查（同时检测是否出现悬空编号如“式(12)”“[1]”）：
    .\.venv\Scripts\python.exe scripts\eval_rag.py --with-generation
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.api.app_config import build_runtime_config, parse_runtime_args  # noqa: E402
from app.core.rag_runtime import RagBootstrap  # noqa: E402

BENCHMARK_CASES: list[dict[str, Any]] = [
    {
        "id": "ddpm_simplified_loss",
        "category": "formula",
        "question": "DDPM 的简化训练目标是什么？它相比原始变分下界丢弃了什么权重项？",
        "expected_paper": "Denoising Diffusion Probabilistic Models",
        "expected_terms": ["simple", "noise", "epsilon", "weight", "variational"],
    },
    {
        "id": "transformer_scaled_dot",
        "category": "formula",
        "question": "Transformer 的缩放点积注意力为什么要除以根号 d_k？",
        "expected_paper": "Attention Is All You Need",
        "expected_terms": ["d_k", "softmax", "dot", "gradient"],
    },
    {
        "id": "transformer_wmt_bleu",
        "category": "table",
        "question": "Transformer big 模型在 WMT 2014 英德和英法翻译任务上的 BLEU 分数分别是多少？",
        "expected_paper": "Attention Is All You Need",
        "expected_terms": ["28.4", "41.8", "BLEU", "WMT"],
    },
    {
        "id": "bert_pretraining",
        "category": "method",
        "question": "BERT 预训练阶段使用了哪两个无监督任务？",
        "expected_paper": "BERT",
        "expected_terms": ["masked", "next sentence", "MLM", "NSP"],
    },
    {
        "id": "resnet_degradation",
        "category": "method",
        "question": "ResNet 提出残差连接是为了解决深层网络中的什么退化问题？",
        "expected_paper": "Deep Residual Learning",
        "expected_terms": ["degradation", "residual", "identity", "shortcut"],
    },
    {
        "id": "gpt3_few_shot",
        "category": "method",
        "question": "GPT-3 的参数规模以及 zero-shot、one-shot、few-shot 评估有何区别？",
        "expected_paper": "Language Models are Few-Shot Learners",
        "expected_terms": ["175", "few-shot", "gradient", "in-context"],
    },
    {
        "id": "cot_emergent",
        "category": "method",
        "question": "Chain-of-Thought 提示在什么模型规模下才能显著提升推理能力？",
        "expected_paper": "Chain-of-Thought Prompting",
        "expected_terms": ["emergent", "scale", "100B", "reasoning"],
    },
    {
        "id": "react_synergy",
        "category": "method",
        "question": "ReAct 框架如何把推理轨迹与外部动作结合起来减少幻觉？",
        "expected_paper": "ReAct",
        "expected_terms": ["thought", "action", "observation", "hallucination"],
    },
    {
        "id": "self_rag_reflection",
        "category": "method",
        "question": "SELF-RAG 使用了哪些反思 token（reflection tokens）来控制按需检索与自我批判？",
        "expected_paper": "SELF-RAG",
        "expected_terms": ["Retrieve", "ISREL", "ISSUP", "ISUSE"],
    },
    {
        "id": "rag_survey_paradigms",
        "category": "overview",
        "question": "RAG 综述把大语言模型的检索增强生成划分成了哪三个主要演进范式？",
        "expected_paper": "Retrieval-Augmented Generation",
        "expected_terms": ["Naive", "Advanced", "Modular"],
    },
    {
        "id": "abstain_out_of_corpus",
        "category": "abstain",
        "question": "AlphaFold 3 在 2024 年 Nature 论文中预测蛋白质-配体复合物的 RMSD 误差是多少？",
        "expected_paper": None,
        "expected_terms": [],
    },
]

_DANGLING_REF_RE = re.compile(
    r"(?:式|公式|目标)\s*[（(]\s*\d{1,3}\s*[）)]|\[\d{1,3}\]"
)


def evaluate_retrieval(
    rag: Any,
    cases: list[dict[str, Any]],
    *,
    use_llm_planner: bool = True,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for case in cases:
        t0 = time.perf_counter()
        if use_llm_planner:
            refs = rag._retrieval_service.get_reference_results(case["question"])
        else:
            refs = rag._retrieval_service.get_reference_results(
                case["question"],
                intent="fact_qa",
                sub_queries=[case["question"]],
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        expected_paper = case["expected_paper"]
        hit_rank = 0
        joined_text = ""
        for rank, item in enumerate(refs[:5], start=1):
            meta = item.get("metadata") or {}
            title = str(meta.get("paper_title") or meta.get("title") or "")
            joined_text += "\n" + str(item.get("text") or "")
            if expected_paper and not hit_rank and expected_paper.lower() in title.lower():
                hit_rank = rank

        terms = case["expected_terms"]
        matched_terms = [t for t in terms if t.lower() in joined_text.lower()]
        term_recall = round(len(matched_terms) / len(terms), 2) if terms else 1.0

        reports.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected_paper": expected_paper,
                "hit_rank": hit_rank,
                "recall_at_5": (hit_rank > 0) if expected_paper else (len(refs) == 0),
                "mrr": round(1.0 / hit_rank, 3) if hit_rank > 0 else 0.0,
                "term_recall": term_recall,
                "matched_terms": matched_terms,
                "retrieved_count": len(refs),
                "latency_ms": elapsed_ms,
            }
        )
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description="ChatSR 学术 RAG 自动化评测")
    parser.add_argument("--with-generation", action="store_true", help="同时评测端到端生成与自包含度")
    parser.add_argument(
        "--no-llm-planner",
        action="store_true",
        help="跳过 LLM 查询改写，直接评测跨语种 Embedding + FTS5 + Rerank 检索质量（零 LLM 费用）",
    )
    parser.add_argument("--json-out", default="", help="可选：保存 JSON 评测报告路径")
    cli_args, _ = parser.parse_known_args()

    # 解析运行时配置（读 config.ini）
    sys.argv = [sys.argv[0]]
    args, _ = parse_runtime_args()
    rt_config = build_runtime_config(args)
    rag = RagBootstrap.create_runtime(rt_config.model_init_kwargs)
    rag.load_corpus_emb(rt_config.model_init_kwargs["chroma_persist_directory"])

    reports = evaluate_retrieval(
        rag, BENCHMARK_CASES, use_llm_planner=not cli_args.no_llm_planner
    )
    pos_cases = [r for r in reports if r["expected_paper"]]
    recall5 = sum(1 for r in pos_cases if r["recall_at_5"]) / max(len(pos_cases), 1)
    mrr = sum(r["mrr"] for r in pos_cases) / max(len(pos_cases), 1)
    avg_term = sum(r["term_recall"] for r in pos_cases) / max(len(pos_cases), 1)
    avg_ms = sum(r["latency_ms"] for r in reports) / max(len(reports), 1)

    print(f"\n=== ChatSR RAG 检索评测结果（{len(pos_cases)} 道有效题 + {len(reports) - len(pos_cases)} 道拒答题） ===")
    for r in reports:
        flag = "PASS" if r["recall_at_5"] else "MISS"
        print(
            f"[{flag}] {r['id']:<24} rank={r['hit_rank']} term={r['term_recall']:.0%} "
            f"chunks={r['retrieved_count']} ({r['latency_ms']}ms)"
        )
    print(
        f"\n汇总：Recall@5={recall5:.1%} | MRR={mrr:.3f} | 关键词覆盖={avg_term:.1%} | 平均耗时={avg_ms:.0f}ms"
    )

    if cli_args.with_generation:
        print("\n=== 端到端回答自包含检查（检测是否存在裸引用/悬空公式号） ===")
        clean_count = 0
        for case in BENCHMARK_CASES[:3]:
            parts: list[str] = []
            for chunk in rag.predict_stream(case["question"]):
                if isinstance(chunk, str):
                    parts.append(chunk)
            answer = "".join(parts)
            body = answer.split("\n\n回答引用内容：")[0]
            dangling = _DANGLING_REF_RE.findall(body)
            ok = len(dangling) == 0 and bool(body.strip())
            if ok:
                clean_count += 1
            print(f"[{'CLEAN' if ok else 'WARN '}] {case['id']}: len={len(body)} dangling={dangling}")
        print(f"自包含率：{clean_count}/3")

    if cli_args.json_out:
        out_path = Path(cli_args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "summary": {
                        "recall_at_5": round(recall5, 4),
                        "mrr": round(mrr, 4),
                        "avg_term_recall": round(avg_term, 4),
                        "avg_latency_ms": round(avg_ms, 1),
                    },
                    "cases": reports,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"报告已写入：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
