#!/usr/bin/env python
"""
批量推理脚本: 索引构建 → A组推理 → B组推理 → 结果汇总

功能:
  - 断点续跑（检查 output/ 下已完成题目）
  - 实时 Token 消耗监控（>4M 告警）
  - 每 10 题自动保存中间结果
  - 进度条 + ETA
  - 最终答案校验 + 提交文件生成

合规:
  - 推理阶段仅 Qwen API
  - 检索仅 BM25
  - 后处理纯规则
"""
import os
import sys
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.utils.config_loader import load_config, get_model_config
from src.utils.logger import setup_logger
from src.utils.io_utils import load_questions, save_answer_csv, save_json
from src.indexing.build_index import build_index
from src.indexing.retriever import Retriever
from src.agent.agent import FinancialAgent
from src.agent.llm_client import QwenClient
from src.inference.answer_validator import AnswerValidator
from src.utils.token_counter import TokenUsage

logger = setup_logger(__name__)

TOKEN_BUDGET = 5_000_000
TOKEN_WARN = 4_000_000
AUTOSAVE_INTERVAL = 10


def run_full_pipeline(splits=("A",), output_dir="output", resume=True,
                      max_workers: int | None = None):
    """运行完整推理流水线"""
    config = load_config()
    model_config = get_model_config()
    paths = config["paths"]

    # ── 1. 构建/加载索引 ──
    index_path = Path(output_dir) / "index" / "keyword_index.pkl"
    if index_path.exists():
        logger.info("加载已有索引...")
        keyword_index = pickle.load(open(index_path, "rb"))
    else:
        logger.info("构建索引...")
        keyword_index = build_index()

    # ── 2. 初始化组件 ──
    api_key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError("请设置 DASHSCOPE_API_KEY 环境变量")

    rate = model_config.get("rate_limit", {})
    worker_count = _resolve_worker_count(max_workers, rate)
    llm_client = QwenClient(
        api_key=api_key,
        rpm=rate.get("requests_per_minute", 120),
        max_concurrent=rate.get("concurrent_requests", 5),
    )
    retriever = Retriever(
        keyword_index, config["retrieval"],
        llm_client=llm_client, model_config=model_config,
    )
    agent = FinancialAgent(
        retriever=retriever, config=config,
        model_config=model_config, llm_client=llm_client,
    )
    validator = AnswerValidator()
    logger.info(f"题目级并发数: {worker_count}")

    # ── 3. 有界并发逐题推理 ──
    all_answers = {}
    all_evidence = {}
    all_questions = []

    for split in splits:
        checkpoint_path = Path(output_dir) / f"checkpoint_{split}.json"
        completed = _load_checkpoint(checkpoint_path) if resume else {}

        questions = load_questions(paths["questions"], split=split)
        if not questions:
            logger.error(f"[{split}组] 未找到题目文件")
            continue

        all_questions.extend(questions)
        total = len(questions)
        start_time = time.monotonic()
        pending_questions = []

        logger.info(f"[{split}组] 已完成的题目: {len(completed)} / {total}")

        for i, q in enumerate(questions):
            qid = q["qid"]

            if qid in completed:
                restored = completed[qid]
                if isinstance(restored, dict) and _is_complete_checkpoint_record(restored):
                    all_answers[qid] = restored.get("answer", "")
                    agent.token_tracker.record(qid, _token_usage_from_dict(restored["tokens"]))
                    all_evidence[qid] = restored["evidence"]
                    logger.info(f"[{i+1}/{total}] {qid}: 跳过 (已完成)")
                    continue
                if resume:
                    logger.info(
                        f"[{i+1}/{total}] {qid}: checkpoint 仅存旧答案，将重新计算以补全 token/evidence"
                    )
                else:
                    all_answers[qid] = restored
                    logger.info(f"[{i+1}/{total}] {qid}: 跳过 (已完成)")
                    continue

            pending_questions.append(q)

        finished_before_run = total - len(pending_questions)
        logger.info(
            f"[{split}组] 待推理题目: {len(pending_questions)} / {total}"
        )

        if pending_questions:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                future_to_question = {
                    executor.submit(_run_question, agent, validator, q): q
                    for q in pending_questions
                }
                finished_new = 0

                for future in as_completed(future_to_question):
                    q = future_to_question[future]
                    qid = q["qid"]
                    try:
                        record = future.result()
                    except Exception as exc:
                        logger.exception(f"[{split}组] {qid}: 推理失败，保留为未完成以便下次重试 ({exc})")
                        all_answers[qid] = ""
                        all_evidence[qid] = {
                            "answer": "",
                            "evidence_retrieval": [],
                            "error": str(exc),
                        }
                        continue

                    answer = record["answer"]
                    all_answers[qid] = answer
                    all_evidence[qid] = record["evidence"]
                    completed[qid] = {
                        "answer": answer,
                        "tokens": record["tokens"],
                        "evidence": record["evidence"],
                    }
                    finished_new += 1

                    total_tokens = agent.token_tracker.total_tokens
                    if total_tokens > TOKEN_WARN:
                        logger.warning(
                            f"Token 告警: {total_tokens:,} / {TOKEN_BUDGET:,} "
                            f"({100*total_tokens/TOKEN_BUDGET:.1f}%)"
                        )

                    elapsed = time.monotonic() - start_time
                    done = finished_before_run + finished_new
                    eta_min = (elapsed / done) * (total - done) / 60 if done > 0 else 0
                    logger.info(
                        f"[{done}/{total}] {qid}: {answer} | "
                        f"tokens={total_tokens:,} | ETA={eta_min:.1f}min"
                    )

                    if finished_new % AUTOSAVE_INTERVAL == 0:
                        ordered_answers = _ordered_by_questions(all_questions, all_answers)
                        ordered_evidence = _ordered_by_questions(all_questions, all_evidence)
                        _save_checkpoint(checkpoint_path, completed)
                        _save_intermediate(output_dir, split, ordered_answers,
                                           agent.token_tracker, ordered_evidence)
                        logger.info(f"中间结果已保存 ({done}/{total})")

        _save_checkpoint(checkpoint_path, completed)
        all_answers = _ordered_by_questions(all_questions, all_answers)
        all_evidence = _ordered_by_questions(all_questions, all_evidence)

    # ── 4. 最终输出 ──
    all_answers = _ordered_by_questions(all_questions, all_answers)
    all_evidence = _ordered_by_questions(all_questions, all_evidence)
    _generate_final_output(output_dir, all_answers, all_questions,
                           agent.token_tracker, all_evidence)
    return all_answers


# ── 辅助函数 ──────────────────────────────────────────────

def _resolve_worker_count(max_workers: int | None, rate: dict) -> int:
    configured = int(rate.get("concurrent_requests", 5) or 1)
    requested = configured if max_workers is None else int(max_workers)
    return max(1, min(requested, configured))


def _run_question(agent: FinancialAgent, validator: AnswerValidator,
                  question: dict) -> dict:
    qid = question["qid"]
    result = agent.answer_question(question)
    _, answer, warns = validator.validate(
        result["answer"], question.get("answer_format", "mcq")
    )
    for warn in warns:
        logger.warning(f"[{qid}] 答案格式告警: {warn}")

    evidence_record = {
        "answer": answer,
        "evidence_retrieval": [
            _format_evidence_item(ev)
            for ev in result.get("evidence", [])[:8]
        ],
    }
    return {
        "qid": qid,
        "answer": answer,
        "tokens": _usage_to_dict(agent.token_tracker.get_question_usage(qid)),
        "evidence": evidence_record,
    }


def _ordered_by_questions(questions: list[dict], data: dict) -> dict:
    ordered = {}
    for q in questions:
        qid = q.get("qid")
        if qid in data:
            ordered[qid] = data[qid]
    for qid, value in data.items():
        if qid not in ordered:
            ordered[qid] = value
    return ordered


def _load_checkpoint(path: Path) -> dict:
    if path.exists():
        try:
            return json.load(open(path, "r", encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(f"读取 checkpoint 失败: {path} ({exc})")
    return {}


def _save_checkpoint(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def _is_complete_checkpoint_record(record: dict) -> bool:
    tokens = record.get("tokens") if isinstance(record, dict) else None
    return bool(
        record.get("answer")
        and isinstance(tokens, dict)
        and "prompt_tokens" in tokens
        and "completion_tokens" in tokens
        and record.get("evidence")
    )


def _usage_to_dict(usage) -> dict:
    if not usage:
        return {"prompt_tokens": 0, "completion_tokens": 0}
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
    }


def _token_usage_from_dict(data: dict) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=int(data.get("prompt_tokens", 0)),
        completion_tokens=int(data.get("completion_tokens", 0)),
    )


def _format_evidence_item(ev: dict) -> dict:
    """生成可追溯 evidence 条目（纯规则截取）。"""
    content = ev.get("content", "")
    return {
        "doc_id": ev.get("doc_id", ""),
        "chunk_id": ev.get("chunk_id", ""),
        "section": ev.get("section", ""),
        "score": ev.get("score", 0),
        "quoted_clause": content[:800],
        "char_start": ev.get("char_start", 0),
        "char_end": ev.get("char_end", 0),
    }


def _save_intermediate(output_dir, split, answers, token_tracker, evidence):
    tmp_dir = Path(output_dir) / "intermediate"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with open(tmp_dir / f"answers_{split}.json", "w", encoding="utf-8") as f:
        json.dump(answers, f, ensure_ascii=False, indent=2)
    save_json(evidence, str(tmp_dir / f"evidence_{split}.json"))


def _generate_final_output(output_dir, answers, questions, token_tracker, evidence):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    validator = AnswerValidator()
    validated = validator.batch_validate(answers, questions)

    token_rows = token_tracker.to_csv_rows()
    for row in token_rows[1:]:
        qid = row["qid"]
        if qid in validated:
            row["answer"] = validated[qid]

    save_answer_csv(validated, token_rows, str(out / "answer.csv"))
    save_json(evidence, str(out / "evidence.json"))

    total_tokens = token_tracker.total_tokens
    logger.info("=" * 50)
    logger.info(f"  批量推理完成: {len(validated)} 题")
    logger.info(f"  Total Tokens: {total_tokens:,}")
    logger.info(f"  Token Score: {token_tracker.token_score:.4f}")
    logger.info(f"  输出: {out / 'answer.csv'}")
    logger.info("=" * 50)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="AFAC2026 赛题四 批量推理")
    ap.add_argument("--splits", nargs="+", default=["A"],
                    choices=["A", "B"], help="要运行的组")
    ap.add_argument("--output", default="output", help="输出目录")
    ap.add_argument("--no-resume", action="store_true", help="禁用断点续跑")
    ap.add_argument("--workers", type=int, default=None,
                    help="题目级并发数，默认使用 rate_limit.concurrent_requests")
    args = ap.parse_args()
    run_full_pipeline(
        splits=args.splits,
        output_dir=args.output,
        resume=not args.no_resume,
        max_workers=args.workers,
    )
