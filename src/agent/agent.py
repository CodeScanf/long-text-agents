"""
Agent 主控：协调检索、记忆、推理、答案生成全流程
"""
from src.utils.logger import setup_logger
from src.utils.token_counter import TokenTracker, TokenUsage
from src.agent.context_manager import ContextManager
from src.agent.memory.memory_manager import MemoryManager
from src.agent.memory.compressor import DynamicCompressor
from src.agent.reasoning.chain_of_thought import ChainOfThought
from src.agent.reasoning.evidence_judge import EvidenceJudge
from src.agent.reasoning.calculator import is_calculation_question, build_calculation_prompt

logger = setup_logger(__name__)


class FinancialAgent:
    """金融长文本问答 Agent"""

    def __init__(self, retriever, config: dict, model_config: dict, llm_client=None):
        self.retriever = retriever
        self.config = config
        self.model_config = model_config
        self.llm_client = llm_client

        agent_cfg = config.get("agent", {})
        self.context_manager = ContextManager(agent_cfg.get("memory", {}))
        self.memory_manager = MemoryManager(agent_cfg.get("memory", {}))
        self.compressor = DynamicCompressor(model_config)
        self.cot = ChainOfThought(agent_cfg.get("reasoning", {}))
        self.token_tracker = TokenTracker()

        # 逐选项判断模式开关
        reasoning_cfg = agent_cfg.get("reasoning", {})
        self.per_option_judge = reasoning_cfg.get("per_option_judge", False)
        if self.per_option_judge:
            self.evidence_judge = EvidenceJudge()

    def answer_question(self, question: dict) -> dict:
        """回答单个问题，返回答案和证据"""
        qid = question.get("qid", "unknown")
        logger.info(f"处理: {qid} | 类型: {question.get('answer_format')}")

        if self.per_option_judge and question.get("options"):
            return self._answer_per_option(question)

        # ── 标准模式：所有证据 + 所有选项 → 一次 CoT ──
        doc_ids = question.get("doc_ids", [])
        evidence_chunks = self.retriever.retrieve_for_question(
            question, token_tracker=self.token_tracker,
        )
        evidence_chunks = self.context_manager.fit_evidence_to_window(evidence_chunks)

        memory_prefix = self.compressor.get_cached_summaries(doc_ids)
        evidence_text = self.context_manager.merge_evidence(evidence_chunks)
        if memory_prefix:
            evidence_text = memory_prefix + "\n\n---\n\n" + evidence_text

        evidence_tokens = self.context_manager.estimate_tokens(evidence_text)
        if self.context_manager.should_compress(evidence_tokens):
            evidence_text = self.compressor.compress_evidence(
                evidence_chunks,
                llm_client=self.llm_client,
                token_tracker=self.token_tracker,
                qid=qid,
            )

        # 计算题使用专用分步模板
        if is_calculation_question(question):
            system_prompt, user_prompt = build_calculation_prompt(question, evidence_text)
            logger.info(f"  [{qid}] 使用计算题专用模板")
        else:
            system_prompt, user_prompt = self.cot.build_prompt(question, evidence_text)
        raw_answer = self._call_llm(system_prompt, user_prompt, qid)
        final_answer = self.cot.parse_response(
            raw_answer, question.get("answer_format", "mcq"), question=question
        )

        self.memory_manager.add_evidence(qid, evidence_chunks)
        self.memory_manager.add_reasoning(qid, "CoT", raw_answer)

        return {
            "qid": qid,
            "answer": final_answer,
            "raw_response": raw_answer,
            "evidence": evidence_chunks,
        }

    # ── 逐选项判断模式 ──────────────────────────────────────

    def _answer_per_option(self, question: dict) -> dict:
        """逐选项独立检索 + 独立判断 → 汇总正确答案

        每选项独立检索证据，独立调用 EvidenceJudge 判断 CORRECT/INCORRECT/UNCERTAIN，
        最后汇总所有 CORRECT 选项。
        合规: 每次判断调用 Qwen API，汇总为纯规则逻辑。
        """
        qid = question.get("qid", "unknown")
        answer_format = question.get("answer_format", "mcq")
        options = question.get("options", {})
        all_evidence = []
        verdicts = {}

        for letter in sorted(options.keys()):
            opt_text = options[letter]
            logger.info(f"  [{qid}] 判断选项 {letter}")

            # 1. 为单个选项检索证据
            opt_evidence = self.retriever.retrieve_for_option(
                question, letter, opt_text
            )
            opt_evidence = self.context_manager.fit_evidence_to_window(
                opt_evidence, max_evidence_tokens=20000  # 每选项更小的窗口
            )
            evidence_text = self.context_manager.merge_evidence(opt_evidence)
            all_evidence.extend(opt_evidence)

            # 2. 构建 EvidenceJudge prompt
            judge_sys, judge_user = self.evidence_judge.build_prompt(
                f"{letter}: {opt_text}", evidence_text
            )

            # 3. 调用 LLM（每选项 max_tokens=1024，控制总量）
            raw = self._call_llm(
                judge_sys, judge_user, qid,
                max_tokens=1024,
            )
            verdict = self.evidence_judge.parse_verdict(raw)
            verdicts[letter] = verdict
            logger.info(f"  [{qid}] 选项 {letter}: {verdict['verdict']}")

        # 4. 汇总：收集所有 CORRECT 选项 → 排序 → 输出
        correct_letters = sorted(
            letter for letter, v in verdicts.items()
            if v["verdict"] == "CORRECT"
        )
        if answer_format in ("mcq", "tf"):
            final_answer = correct_letters[0] if correct_letters else ""
        else:
            final_answer = "".join(correct_letters)

        # 如果全部 UNCERTAIN，回退到最高置信度的选项
        if not final_answer:
            all_uncertain = all(v["verdict"] == "UNCERTAIN" for v in verdicts.values())
            if all_uncertain and verdicts:
                # 找 reason 最长的（信息最多的判断）
                best = max(verdicts.items(), key=lambda kv: len(kv[1].get("reason", "")))
                final_answer = best[0]
                logger.info(f"  [{qid}] 全部 UNCERTAIN，选最可信选项: {final_answer}")

        # 5. 记录记忆
        self.memory_manager.add_evidence(qid, all_evidence)
        self.memory_manager.add_reasoning(
            qid, "PerOption", {k: v["verdict"] for k, v in verdicts.items()}
        )

        return {
            "qid": qid,
            "answer": final_answer,
            "raw_response": str(verdicts),
            "evidence": all_evidence[:5],
        }

    # ── LLM 调用 ────────────────────────────────────────────

    def _call_llm(self, system_prompt: str, user_prompt: str, qid: str,
                  max_tokens: int | None = None) -> str:
        """调用 Qwen 系列模型 API"""
        if not self.llm_client:
            logger.warning("LLM 客户端未初始化")
            return ""

        model = self.model_config.get("models", {}).get("reasoning", {}).get(
            "primary", "qwen-plus"
        )
        api_params = self.model_config.get("api_params", {})
        if max_tokens is None:
            max_tokens = api_params.get("max_tokens", 2048)

        try:
            response = self.llm_client.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                model=model,
                temperature=api_params.get("temperature", 0.0),
                max_tokens=max_tokens,
                enable_thinking=api_params.get("enable_thinking", False),
            )
            if hasattr(response, "usage"):
                self.token_tracker.record(qid, TokenUsage(
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                ))
            return response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            return ""
