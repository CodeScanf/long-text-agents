"""
Agent 推理入口：加载索引 → 读取题目 → 运行推理 → 生成结果
"""
import os
import sys
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.config_loader import load_config, get_model_config
from src.utils.logger import setup_logger
from src.utils.io_utils import load_questions, save_answer_csv, save_json
from src.indexing.retriever import Retriever
from src.agent.agent import FinancialAgent
from src.agent.llm_client import QwenClient
from src.agent.find_tool import FindToolExecutor

logger = setup_logger(__name__)


def _resolve_worker_count(max_workers: int | None, rate_limit: dict) -> int:
    configured = int(rate_limit.get("concurrent_requests", 5) or 1)
    requested = configured if max_workers is None else int(max_workers)
    return max(1, min(requested, configured))


def run_agent(split: str = "A", output_path: str = "output/answer.csv",
              max_workers: int | None = None):
    """运行 Agent 推理流水线"""
    config = load_config()
    model_config = get_model_config()
    paths = config["paths"]

    # 初始化 Qwen API 客户端（仅限阿里云百炼 Qwen 系列）
    dashscope_cfg = config.get("dashscope", model_config.get("dashscope", {}))
    api_key = dashscope_cfg.get("api_key", "")
    if not api_key or api_key == "your_api_key_here":
        api_key = os.environ.get("DASHSCOPE_API_KEY", "")
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError(
            "未设置 DASHSCOPE_API_KEY。请复制 config/model_config.yaml "
            "为 config/model_config.local.yaml 并填入真实 API Key"
        )
    rate_limit = model_config.get("rate_limit", {})
    worker_count = _resolve_worker_count(max_workers, rate_limit)
    llm_client = QwenClient(
        api_key=api_key,
        base_url=dashscope_cfg.get("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        rpm=rate_limit.get("requests_per_minute", 120),
        max_concurrent=rate_limit.get("concurrent_requests", 5),
    )
    logger.info("Qwen API 客户端已初始化")
    logger.info(f"题目级并发数: {worker_count}")

    # 混合模式：find_tool 模式下也加载 BM25 索引用于初始检索
    use_find_tool = config.get("agent", {}).get("reasoning", {}).get("use_find_tool", False)
    find_tool = None
    retriever = None

    # 始终加载 BM25 索引
    index_path = Path("output/index/keyword_index.pkl")
    if index_path.exists():
        with open(index_path, "rb") as f:
            keyword_index = pickle.load(f)
        logger.info("已加载 BM25 索引（混合模式）" if use_find_tool else "已加载预构建索引（标准模式）")
    else:
        logger.warning("索引不存在，重新构建...")
        from src.indexing.build_index import build_index
        keyword_index = build_index()

    retriever = Retriever(
        keyword_index, config["retrieval"],
        llm_client=llm_client, model_config=model_config,
    )

    if use_find_tool:
        find_tool = FindToolExecutor.build_and_return()
        logger.info("混合模式已启用：BM25 初始召回 + find 工具补充搜索")
    else:
        logger.info("标准模式：BM25 检索 -> COT 推理")

    agent = FinancialAgent(
        retriever=retriever,
        config=config,
        model_config=model_config,
        llm_client=llm_client,
        find_tool=find_tool,
    )

    answer_fn = agent.answer_with_find_tool if use_find_tool else agent.answer_question

    questions = load_questions(paths["questions"], split=split)
    logger.info(f"已加载 {len(questions)} 道题目 ({split}组)")

    result_by_qid = {}
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_question = {
            executor.submit(answer_fn, question): question
            for question in questions
        }
        for future in as_completed(future_to_question):
            question = future_to_question[future]
            qid = question["qid"]
            try:
                result = future.result()
            except Exception as exc:
                logger.exception(f"  {qid}: 推理失败 ({exc})")
                result_by_qid[qid] = {
                    "qid": qid,
                    "answer": "",
                    "evidence": [],
                    "error": str(exc),
                }
                continue
            result_by_qid[qid] = result
            logger.info(f"  {qid}: {result['answer']}")

    answers = {}
    evidence_output = {}
    for question in questions:
        qid = question["qid"]
        if qid not in result_by_qid:
            continue
        result = result_by_qid[qid]
        answers[qid] = result["answer"]
        evidence_output[qid] = {
            "answer": result["answer"],
            "evidence_retrieval": [
                {
                    "doc_id": ev.get("doc_id", ""),
                    "chunk_id": ev.get("chunk_id", ""),
                    "section": ev.get("section", ""),
                    "score": ev.get("score", 0),
                    "quoted_clause": ev.get("content", "")[:800],
                }
                for ev in result.get("evidence", [])[:8]
            ],
        }

    save_answer_csv(answers, agent.token_tracker.to_csv_rows(), output_path)
    save_json(evidence_output, str(Path(output_path).parent / "evidence.json"))

    logger.info(f"完成！Total Tokens: {agent.token_tracker.total_tokens:,}")
    logger.info(f"Token Score: {agent.token_tracker.token_score:.4f}")
    logger.info(f"结果保存至: {output_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="运行 Agent 推理")
    ap.add_argument("--set", type=str, default="A", choices=["A", "B"])
    ap.add_argument("--output", type=str, default="output/answer.csv")
    ap.add_argument("--workers", type=int, default=None,
                    help="题目级并发数，默认使用 rate_limit.concurrent_requests")
    args = ap.parse_args()
    run_agent(split=args.set, output_path=args.output, max_workers=args.workers)
