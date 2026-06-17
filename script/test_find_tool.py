#!/usr/bin/env python
"""
测试 Find 工具模式 — 针对财务报表问题（最低准确率领域）
用法:
  python script/test_find_tool.py --qid fin_a_002
  python script/test_find_tool.py --all
"""
import sys, os, csv, pickle, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv
load_dotenv()

from src.utils.logger import setup_logger
from src.utils.config_loader import load_config, get_model_config
from src.agent.llm_client import QwenClient
from src.agent.agent import FinancialAgent
from src.agent.find_tool import FindToolExecutor
from src.inference.answer_validator import AnswerValidator
from src.indexing.retriever import Retriever
from src.indexing.keyword_index import KeywordIndex

logger = setup_logger(__name__)

REF_ANSWERS = {}
ref_path = Path("output/reference_answers.csv")
if ref_path.exists():
    with open(ref_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            REF_ANSWERS[row["qid"]] = row["answer"]


def init_components(domain="financial_reports", questions=None):
    config = load_config()
    model_config = get_model_config()
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("请设置 DASHSCOPE_API_KEY")
    rate = model_config.get("rate_limit", {})

    find_domain = None if domain == "all" else domain
    find_tool = FindToolExecutor.build_and_return(domain=find_domain)

    llm_client = QwenClient(
        api_key=api_key,
        rpm=rate.get("requests_per_minute", 120),
        max_concurrent=rate.get("concurrent_requests", 5),
    )

    # 加载 BM25 索引用作 Phase 1 初始检索
    index_path = Path("output/index/keyword_index.pkl")
    if index_path.exists():
        with open(index_path, "rb") as f:
            keyword_index = pickle.load(f)
        retriever = Retriever(
            keyword_index, config.get("retrieval", {}),
            llm_client=llm_client, model_config=model_config,
        )
        logger.info("BM25 索引已加载，用于初始检索")
    else:
        logger.warning("BM25 索引不存在，将使用 find 正则搜索作为初始检索")
        retriever = None
    agent = FinancialAgent(
        retriever=retriever, config=config, model_config=model_config,
        llm_client=llm_client, find_tool=find_tool,
    )
    validator = AnswerValidator()
    return agent, validator


def load_questions(domain="insurance"):
    if domain == "all":
        domains = ["insurance", "regulatory", "financial_contracts", "financial_reports", "research"]
        all_qs = []
        for d in domains:
            qfile = Path("questions/group_a") / f"{d}_questions.json"
            qs = json.load(open(qfile, encoding="utf-8"))
            all_qs.extend(qs)
        return all_qs
    qfile = Path("questions/group_a") / f"{domain}_questions.json"
    return json.load(open(qfile, encoding="utf-8"))


def test_one(agent, validator, q):
    qid = q["qid"]
    result = agent.answer_with_find_tool(q)  # Qwen tool-calling 模式
    answer = result["answer"]
    _, corrected, _ = validator.validate(answer, q.get("answer_format", "mcq"))
    ref = REF_ANSWERS.get(qid, "?")
    match = corrected == ref
    mark = "+" if match else "-"

    # 获取该题 token 消耗
    usage = agent.token_tracker.get_question_usage(qid)
    if usage:
        tok_str = f"p={usage.prompt_tokens} c={usage.completion_tokens} t={usage.total}"
    else:
        tok_str = "N/A"

    print(f"  {mark} {qid}: [{corrected or '(空)':4s}] ref=[{ref:4s}]  Token: {tok_str}")
    return match, corrected, ref


def main():
    import argparse
    from concurrent.futures import ThreadPoolExecutor, as_completed

    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", type=str)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--domain", type=str, default="insurance",
                    help="领域: insurance/regulatory/financial_contracts/financial_reports/research/all")
    ap.add_argument("--workers", type=int, default=3, help="并发 worker 数")
    args = ap.parse_args()

    agent, validator = init_components(domain=args.domain)
    questions = load_questions(domain=args.domain)

    if args.qid:
        qs = [q for q in questions if q["qid"] == args.qid]
    elif args.all:
        qs = questions
    else:
        logger.info("请指定 --qid 或 --all")
        return

    if not qs:
        logger.warning("未找到匹配题目")
        return

    domain_labels = {"insurance": "保险", "regulatory": "监管法规",
                     "financial_contracts": "金融合同", "financial_reports": "财务报表",
                     "research": "行业研报", "all": "全领域"}
    domain_label = domain_labels.get(args.domain, args.domain)
    print(f"\n{'='*60}")
    print(f"测试 {len(qs)} 道{domain_label}题 | 并发 worker={args.workers}")
    print(f"模式: Qwen tool-calling (BM25 + find 混合)")
    print(f"{'='*60}\n")

    # 并发执行（按 qid 索引结果，保证顺序）
    results_by_qid = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_map = {executor.submit(test_one, agent, validator, q): q["qid"] for q in qs}
        for future in as_completed(future_map):
            qid = future_map[future]
            try:
                results_by_qid[qid] = future.result()
            except Exception as exc:
                print(f"  ! {qid}: 异常 ({exc})")
                results_by_qid[qid] = (False, "", "?")
    results = [results_by_qid[q["qid"]] for q in qs]

    # ── 统计 ──
    correct = sum(1 for r in results if r[0])
    total = len(results)

    # ── Token 消耗汇总 ──
    total_prompt = agent.token_tracker.prompt_tokens
    total_completion = agent.token_tracker.completion_tokens
    total_tokens = agent.token_tracker.total_tokens
    token_score = agent.token_tracker.token_score

    print(f"\n{'='*60}")
    print(f"准确率: {correct}/{total} = {correct/total*100:.1f}%")
    print(f"{'='*60}")
    print(f"\nToken 消耗:")
    print(f"  Prompt tokens:     {total_prompt:>12,}")
    print(f"  Completion tokens: {total_completion:>12,}")
    print(f"  Total tokens:      {total_tokens:>12,}")
    print(f"  Token 预算:        5,000,000")
    print(f"  Token 效率分:      {token_score:.4f}")
    print(f"  最终得分估算:       {100 * (correct/total) * (0.7 + 0.3 * token_score):.2f}")

    # ── 逐题 Token 明细 ──
    print(f"\n逐题 Token 明细:")
    for q in qs:
        usage = agent.token_tracker.get_question_usage(q["qid"])
        if usage:
            print(f"  {q['qid']}: p={usage.prompt_tokens:>6,} c={usage.completion_tokens:>5,} t={usage.total:>7,}")
        else:
            print(f"  {q['qid']}: N/A")

    # ── 错误明细 ──
    errors = [(q["qid"], r[1], r[2]) for q, r in zip(qs, results) if not r[0]]
    if errors:
        print(f"\n错误题 ({len(errors)}):")
        for qid, got, ref in errors:
            print(f"  {qid}: got=[{got or '(空)':4s}] ref=[{ref:4s}]")

    print(f"\n对比: 标准CoT模式在top_k=10时财报准确率=45%")
    print(f"      Find工具模式准确率={correct/total*100:.1f}%")


if __name__ == "__main__":
    main()
