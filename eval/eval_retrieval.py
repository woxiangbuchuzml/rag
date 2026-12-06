# -*- coding: utf-8 -*-
"""检索侧离线评测：recall@k / MRR / 空上下文率 / 相似度校准。

只调用 embedding + Milvus，不调用 LLM，因此零 API 费用。

在仓库根目录（ragbasic-master/）下执行：
    python eval/eval_retrieval.py --strategy structure --filter-mode le
    python eval/eval_retrieval.py --strategy structure --filter-mode ge

说明
----
* 依赖项目自身的 milvus.py（bge-m3 + MilvusClient）与各分块模块。
* 评测集：eval/eval_set.jsonl，每行 {"qid","question","type","gold":[...]}。
  gold 是"答案里必须出现的短语"，做子串匹配，这样换分块策略不用重新标注。
* 度量：集合里显式指定 metric_type="COSINE"（与项目默认一致，越大越相似）。
  --filter-mode le 复现项目当前逻辑（distance <= 阈值才保留）；
  --filter-mode ge 是修正后的逻辑（相似度 >= 阈值才保留）。
  对比时固定同一个阈值（默认 0.5），只切换方向，保证只有一个变量在变。
* recall@k / MRR 衡量"召回层"（过滤前），空上下文率衡量"过滤层"——两者分开看，
  才能区分是 embedding 不行，还是阈值把好结果丢了。
* 延迟：建库分别记录 embedding / 插入耗时；每道 query 记录 search 耗时
  （含 query embedding + Milvus 检索，**不含 LLM 生成**），汇总 mean/p50/p95。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

COLLECTION = "eval_chunks"
DB_NAME = "eval_tmp"
BATCH = 64


# ---------------------------------------------------------------- eval set
def load_eval_set(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} 不是合法 JSON：{exc}") from exc
    if not items:
        raise ValueError(f"评测集为空：{path}")
    return items


def normalize(text: str) -> str:
    """去掉所有空白后做子串匹配，避开换行/空格/全半角差异。"""
    return "".join(str(text).split())


# ---------------------------------------------------------------- chunking
def build_chunks(strategy: str, corpus_dir: str | None) -> list[Any]:
    import config

    target = str(corpus_dir or config.document_path)
    # 分块模块会 print 预览，评测时屏蔽，避免刷屏
    with contextlib.redirect_stdout(io.StringIO()):
        if strategy == "structure":
            import structureChunk
            chunks = structureChunk.structure_chunk_documents(target)
        elif strategy == "fixed":
            import fixedSizeChunk
            chunks = fixedSizeChunk.fixed_size_chunk_documents(target, 500, 50)
        elif strategy == "sentence":
            import sentenceChunk
            chunks = sentenceChunk.sentence_chunk_documents(target, 5)
        elif strategy == "recursive":
            import recursiveChunk
            chunks = recursiveChunk.recursive_chunk_documents(target)
        else:
            raise ValueError(f"未知分块策略：{strategy}")

    return [c for c in chunks if getattr(c, "text", "").strip()]


# ---------------------------------------------------------------- index
def _remove_db_path(path: Path) -> None:
    """删除评测库。

    Milvus Lite 2.x 把 uri 当一个文件，3.x 当目录；两种都要能清掉，
    否则第二次运行会卡在残留数据上。
    """
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
        return
    with contextlib.suppress(OSError):
        path.unlink()


def build_index(chunks: list[Any], dimension: int) -> tuple[int, dict[str, float]]:
    import milvus

    db_path = REPO_ROOT / f"{DB_NAME}.db"
    _remove_db_path(db_path)

    milvus.create_db(DB_NAME)
    client = milvus.get_client()
    if client.has_collection(COLLECTION):
        client.drop_collection(collection_name=COLLECTION)

    # 显式声明度量方式：COSINE，越大越相似
    client.create_collection(
        collection_name=COLLECTION,
        dimension=dimension,
        metric_type="COSINE",
    )

    texts = [c.text for c in chunks]
    vectors: list[list[float]] = []
    t_embed0 = time.perf_counter()
    for start in range(0, len(texts), BATCH):
        vectors.extend(
            milvus.embed_model.get_text_embedding_batch(
                texts=texts[start:start + BATCH],
                show_progress=True,
            )
        )
    embed_s = time.perf_counter() - t_embed0

    rows = [
        {"id": i, "vector": vec, "text": text}
        for i, (vec, text) in enumerate(zip(vectors, texts), start=1)
    ]
    t_insert0 = time.perf_counter()
    for start in range(0, len(rows), BATCH):
        milvus.insert(COLLECTION, rows[start:start + BATCH])
    insert_s = time.perf_counter() - t_insert0

    try:
        client.load_collection(collection_name=COLLECTION)
    except Exception as exc:  # noqa: BLE001 - 某些版本插入后自动加载
        print(f"[warn] load_collection 失败（可能是自动加载）：{exc}")
    return len(rows), {"embed_s": embed_s, "insert_s": insert_s}


def search(question: str, top_k: int) -> list[dict[str, Any]]:
    import milvus

    results = milvus.search_by_text(
        COLLECTION,
        text=question,
        limit=top_k,
        fields=["id", "text"],
    )
    return results[0] if results else []


# ---------------------------------------------------------------- metrics
def evaluate(
    items: list[dict[str, Any]],
    top_k: int,
    threshold: float,
    filter_mode: str,
) -> dict[str, Any]:
    detail: list[dict[str, Any]] = []

    for item in items:
        t0 = time.perf_counter()
        hits = search(item["question"], top_k)
        search_ms = (time.perf_counter() - t0) * 1000.0
        sims = [float(h.get("distance", 0.0)) for h in hits]
        texts = [((h.get("entity") or {}).get("text") or "") for h in hits]

        kept = [
            (sim, text)
            for sim, text in zip(sims, texts)
            if (sim <= threshold if filter_mode == "le" else sim >= threshold)
        ]

        gold = [normalize(g) for g in item.get("gold", [])]
        first_hit_rank: int | None = None
        if gold:
            for rank, text in enumerate(texts, start=1):
                if any(g in normalize(text) for g in gold):
                    first_hit_rank = rank
                    break

        detail.append(
            {
                "qid": item.get("qid"),
                "question": item["question"],
                "type": item.get("type", "answerable"),
                "gold": item.get("gold", []),
                "first_hit_rank": first_hit_rank,
                "top1_sim": sims[0] if sims else 0.0,
                "kept": len(kept),
                "search_ms": search_ms,
                "top1_text": texts[0][:120] if texts else "",
            }
        )

    ans = [d for d in detail if d["type"] == "answerable"]
    unans = [d for d in detail if d["type"] != "answerable"]

    def rate(rows: list[dict[str, Any]], pred) -> float:
        return sum(1 for r in rows if pred(r)) / len(rows) if rows else 0.0

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    summary = {
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "recall@1": rate(ans, lambda r: (r["first_hit_rank"] or 10**9) <= 1),
        "recall@3": rate(ans, lambda r: (r["first_hit_rank"] or 10**9) <= 3),
        "recall@5": rate(ans, lambda r: (r["first_hit_rank"] or 10**9) <= 5),
        "empty_context_rate": rate(ans, lambda r: r["kept"] == 0),
        "answerable_top1_mean": mean([r["top1_sim"] for r in ans]),
        "unanswerable_top1_mean": mean([r["top1_sim"] for r in unans]),
        "unanswerable_false_positive_rate": rate(unans, lambda r: r["kept"] > 0),
        "detail": detail,
    }
    # MRR 用严格口径：没召回的题记 0 分（不把它从分母里剔除）
    summary["mrr"] = mean(
        [(1.0 / r["first_hit_rank"]) if r["first_hit_rank"] else 0.0 for r in ans]
    )

    # 延迟：质量指标是确定性的，延迟会抖，所以报 p50/p95 而不是"最慢那次"
    lat = sorted(d["search_ms"] for d in detail)

    def pct(p: float) -> float:
        if not lat:
            return 0.0
        idx = min(len(lat) - 1, max(0, int(round(p / 100.0 * (len(lat) - 1)))))
        return lat[idx]

    summary["latency_mean_ms"] = mean(lat)
    summary["latency_p50_ms"] = pct(50)
    summary["latency_p95_ms"] = pct(95)
    return summary


# ---------------------------------------------------------------- output
def print_report(summary: dict[str, Any], args: argparse.Namespace) -> None:
    print("\n" + "=" * 78)
    print(f"策略={args.strategy}  过滤={args.filter_mode}(阈值={args.threshold})  top_k={args.topk}")
    print(f"语料={args.dir or '<config.document_path>'}  可答题={summary['n_answerable']}  "
          f"不可答题={summary['n_unanswerable']}")
    print("-" * 78)
    print(f"R@1={summary['recall@1']:.2f}  R@3={summary['recall@3']:.2f}  R@5={summary['recall@5']:.2f}  "
          f"MRR={summary['mrr']:.3f}")
    print(f"空上下文率={summary['empty_context_rate']:.2f}  "
          f"可答top1均值={summary['answerable_top1_mean']:.3f}  "
          f"不可答top1均值={summary['unanswerable_top1_mean']:.3f}  "
          f"无答案误召回率={summary['unanswerable_false_positive_rate']:.2f}")
    print(f"检索延迟 mean={summary['latency_mean_ms']:.1f}ms  "
          f"p50={summary['latency_p50_ms']:.1f}ms  p95={summary['latency_p95_ms']:.1f}ms  "
          f"（含 query embedding + Milvus 检索，不含 LLM）")
    print("-" * 78)
    print("| 策略 | 过滤 | R@1 | R@3 | R@5 | MRR | 空上下文率 | 可答top1 | 不可答top1 | p50(ms) | p95(ms) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    print(
        f"| {args.strategy} | {args.filter_mode} | {summary['recall@1']:.2f} | "
        f"{summary['recall@3']:.2f} | {summary['recall@5']:.2f} | {summary['mrr']:.3f} | "
        f"{summary['empty_context_rate']:.2f} | {summary['answerable_top1_mean']:.3f} | "
        f"{summary['unanswerable_top1_mean']:.3f} | {summary['latency_p50_ms']:.1f} | "
        f"{summary['latency_p95_ms']:.1f} |"
    )
    print("=" * 78)

    misses = [d for d in summary["detail"] if d["type"] == "answerable" and not d["first_hit_rank"]]
    if misses:
        print(f"\n未召回的题（{len(misses)} 条），可直接作为报告里的错例：")
        for d in misses:
            print(f"  - [{d['qid']}] {d['question']}  gold={d['gold']}  "
                  f"top1_sim={d['top1_sim']:.3f}  top1={d['top1_text']!r}")


def cleanup() -> None:
    try:
        import milvus

        client = milvus.get_client()
        if client is not None:
            with contextlib.suppress(Exception):
                client.close()
    except Exception:  # noqa: BLE001
        pass

    db_path = REPO_ROOT / f"{DB_NAME}.db"
    _remove_db_path(db_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 检索离线评测")
    parser.add_argument("--strategy", default="structure",
                        choices=["structure", "fixed", "sentence", "recursive"])
    parser.add_argument("--dir", default=None, help="语料目录，默认 config.document_path")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="过滤阈值；le=保留 <= 阈值（旧逻辑），ge=保留 >= 阈值（修后）")
    parser.add_argument("--filter-mode", default="le", choices=["le", "ge"])
    parser.add_argument("--dim", type=int, default=1024, help="bge-m3=1024；换小模型时改这里")
    parser.add_argument("--eval-set", default=str(REPO_ROOT / "eval" / "eval_set.jsonl"))
    parser.add_argument("--out", default=None, help="把逐题明细写成 json")
    parser.add_argument("--keep-db", action="store_true", help="保留 eval_tmp.db 便于排查")
    args = parser.parse_args()

    items = load_eval_set(Path(args.eval_set))
    chunks = build_chunks(args.strategy, args.dir)
    if not chunks:
        print("分块结果为空，检查语料目录。", file=sys.stderr)
        return 2
    print(f"分块数={len(chunks)}  平均长度={sum(len(c.text) for c in chunks) / len(chunks):.0f} 字符")

    try:
        n, timings = build_index(chunks, args.dim)
        print(f"已入库 {n} 条（维度 {args.dim}）  建库耗时："
              f"embedding {timings['embed_s']:.1f}s + 插入 {timings['insert_s']:.1f}s")
        # 预热：第一条 query 常含首次调用开销，先跑一条不计入统计
        search(items[0]["question"], args.topk)
        summary = evaluate(items, args.topk, args.threshold, args.filter_mode)
        summary["index_embed_s"] = timings["embed_s"]
        summary["index_insert_s"] = timings["insert_s"]
        print_report(summary, args)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"逐题明细已写入 {out_path}")
    finally:
        if not args.keep_db:
            cleanup()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
