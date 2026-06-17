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
from src.agent.find_tool import FindToolExecutor, FIND_TOOL_DEFINITION
import re, json

logger = setup_logger(__name__)


class FinancialAgent:
    """金融长文本问答 Agent"""

    def __init__(self, retriever, config: dict, model_config: dict, llm_client=None,
                 find_tool: FindToolExecutor | None = None):
        self.retriever = retriever
        self.config = config
        self.model_config = model_config
        self.llm_client = llm_client
        self.find_tool = find_tool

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

    # ── FIND补充模式 ──────────────────────────────────────

    def answer_with_tools(self, question: dict) -> dict:
        """BM25全局检索+逐选项检索 → 合并证据 → Qwen CoT判断。

        对比标准模式（只看全局top-10），本模式额外为每个选项做一次BM25搜索，
        确保每个选项都有针对性的证据。
        """
        qid = question.get("qid", "unknown")
        answer_format = question.get("answer_format", "mcq")
        logger.info(f"[增强检索] {qid}")

        if not self.retriever:
            return self.answer_question(question)

        # 1. 全局检索 top-6
        all_chunks = self.retriever.retrieve_for_question(
            question, token_tracker=self.token_tracker,
        )[:6]
        seen = {c["chunk_id"] for c in all_chunks}

        # 2. 每个选项独立检索 top-3 → 补充不重复的
        for letter, opt_text in question.get("options", {}).items():
            opt_chunks = self.retriever.retrieve_for_option(
                question, letter, opt_text
            )[:3]
            for c in opt_chunks:
                if c["chunk_id"] not in seen:
                    all_chunks.append(c)
                    seen.add(c["chunk_id"])

        # 3. 合并 → CoT
        evidence = self.context_manager.merge_evidence(all_chunks[:15])
        sys_p, user_p = self.cot.build_prompt(question, evidence)
        raw = self._call_llm(sys_p, user_p, qid)
        ans = self.cot.parse_response(raw, answer_format, question=question)
        logger.info(f"  [{qid}] -> {ans}")
        return {"qid": qid, "answer": ans,
                "raw_response": raw, "evidence": all_chunks[:10]}

    def _reasoning_model(self) -> str:
        return self.model_config.get("models", {}).get("reasoning", {}).get(
            "primary", "qwen-plus"
        )

    # ── Find tool-calling 模式 ──────────────────────────────────

    FINDTOOL_SYSTEM_PROMPT = """你是一个金融文档问答专家，基于文档证据回答选择题。

## 流程
1. 【初始检索】系统已自动用 BM25 搜索了相关文档，高质量的初始结果见下方"初步检索结果"。
2. 【补充检索】如果某项证据还不够精确，可以调用 find 工具搜索 1~2 个关键词来补充。**最多调用 3 次**。
3. 【作答】每次收到搜索结果后，判断证据是否充分。只有当所有选项都已判断，或搜索次数已用完时，才输出推理过程和 FINAL_ANSWER。

## find 工具说明
- 在文档中精确匹配关键词，返回匹配行及上下各 5 行上下文（类似 Ctrl+F）
- 参数: query(搜索词), top_k(返回段落数,默认3), doc_ids(限定文档)
- 每次只搜一个概念，搜索词要精简

✅ 必须调用 find 的场景：
1. 需要**具体数字**（收入、利润、比例、年份、金额等）→ 搜索数字和对应科目名
2. 需要**专业术语、条款号、法规名**的定义或内容 → 搜索该术语/条款号
3. 需要**验证某个选项**是否与文档一致 → 搜索该选项中的关键词
4. 涉及**特定公司、产品、法规名称** → 搜索该名称
5. 对某个事实的准确表述**不确定** → 先搜索再回答

## 关键约束
- 最多调用 3 次 find。3 次后必须直接给出 FINAL_ANSWER。
- 如果初步检索结果已经足够判断所有选项，直接推理作答，不要调用 find。
- 不得只验证第一个看似正确的选项就结束。多选题必须逐项判断所有选项。
- 如果某个选项证据不足，标记为 EVIDENCE_GAP，不选；不要因为未搜索到就默认正确。

## 推理结构（必须遵守）
输出 FINAL_ANSWER 前，必须按选项字母逐项给出判断，每个选项恰好出现一次：
A: CONFIRMED_CORRECT / INCORRECT / EVIDENCE_GAP — 关键证据或缺口说明
B: CONFIRMED_CORRECT / INCORRECT / EVIDENCE_GAP — 关键证据或缺口说明
C: CONFIRMED_CORRECT / INCORRECT / EVIDENCE_GAP — 关键证据或缺口说明
D: CONFIRMED_CORRECT / INCORRECT / EVIDENCE_GAP — 关键证据或缺口说明

判定规则：
- CONFIRMED_CORRECT：有明确字面证据支持该选项。
- INCORRECT：证据与该选项矛盾，或数字/日期/条件不一致。
- EVIDENCE_GAP：证据不足以确认该选项，多选题中视为不选。
- 单选题：在所有选项中选择唯一最符合证据的选项。
- 多选题：只收集 CONFIRMED_CORRECT 的选项，按字母序输出。
- 判断题：A 表示陈述正确，B 表示陈述错误；仍需说明证据对比。

## 答案输出格式
输出逐项推理过程，然后严格以以下格式结尾：
FINAL_ANSWER: <字母>
- 单选 → 单个大写字母（如 A）
- 多选 → 字母序拼接（如 ABD）
- 判断 → A（正确）或 B（错误）
最后一行必须是 FINAL_ANSWER:，不得有其他内容。"""

    def _build_findtool_system_prompt(self, question: dict) -> str:
        """构建 find 工具模式的 system prompt = 通用约束 + 领域提示"""
        domain = question.get("domain", "")
        domain_hints = {
            "insurance": "注意：保额计算、免赔额条件、等待期、除外责任、现金价值。不同产品同名术语数值不同。",
            "regulatory": "注意：条款号与适用条件、表决比例、披露时限、适用范围、法规层级。关注临界值措辞。",
            "financial_contracts": "注意：利率/收益率、违约责任、担保覆盖、关键日期。条件和例外触发边界。",
            "financial_reports": "注意：科目金额、财务比率、同比变化、口径一致性（合并/母公司）。引用具体数据和章节。",
            "research": "注意：区分事实与预测、评级变化原因、行业对比、风险提示、研报时效性。",
        }
        hint = domain_hints.get(domain, "")
        if hint:
            return self.FINDTOOL_SYSTEM_PROMPT + f"\n\n## 领域提示\n{hint}"
        return self.FINDTOOL_SYSTEM_PROMPT

    def answer_with_find_tool(self, question: dict) -> dict:
        """三阶段流程：BM25初始检索 → 模型用find补充（最多3次）→ 末轮强制作答

        Phase 1: BM25 全局检索 + 逐选项检索，生成高质量初始证据
        Phase 2: 模型可调用 find 工具做精确补充搜索（最多3次）
        Phase 3: 超轮次后强制一次无tools推理，确保始终输出答案
        """
        qid = question.get("qid", "unknown")
        answer_format = question.get("answer_format", "mcq")
        logger.info(f"[Find工具] {qid}")

        if not self.llm_client:
            logger.warning(f"  [{qid}] llm_client 未初始化，无法处理")
            return {"qid": qid, "answer": "", "raw_response": "", "evidence": []}

        # ── Phase 1: BM25 初始检索 ──
        initial_evidence_parts = []
        if self.retriever:
            # 全局 BM25 检索 top-6
            all_chunks = self.retriever.retrieve_for_question(
                question, token_tracker=self.token_tracker,
            )[:6]
            seen = {c["chunk_id"] for c in all_chunks}

            # 每选项独立 BM25 检索 top-3 → 补充不重复的
            for letter, opt_text in question.get("options", {}).items():
                opt_chunks = self.retriever.retrieve_for_option(
                    question, letter, opt_text
                )[:3]
                for c in opt_chunks:
                    if c["chunk_id"] not in seen:
                        all_chunks.append(c)
                        seen.add(c["chunk_id"])

            initial_evidence_parts = all_chunks[:15]
            initial_evidence_parts = self.context_manager.fit_evidence_to_window(
                initial_evidence_parts
            )
            evidence_text = self.context_manager.merge_evidence(initial_evidence_parts)
        elif self.find_tool:
            # fallback: find 正则搜索（BM25 不可用时的原始逻辑）
            initial_query = question.get("question", "")
            for v in question.get("options", {}).values():
                initial_query += " " + v
            evidence_text = self.find_tool.execute({
                "query": initial_query[:300],
                "doc_ids": question.get("doc_ids"),
                "domain": question.get("domain"),
                "top_k": 5,
            })
        else:
            # 无任何检索能力 → 降级标准模式
            return self.answer_question(question)

        # ── 构建首轮消息（含初始证据） ──
        system_prompt = self._build_findtool_system_prompt(question)
        options_text = "\n".join(
            f"{k}: {v}" for k, v in question.get("options", {}).items()
        )
        option_letters = "".join(sorted(question.get("options", {}).keys()))
        user_content = (
            f"## 题目\n{question.get('question', '')}\n\n"
            f"## 题型\n{answer_format}\n\n"
            f"## 必须逐项判断的选项\n{option_letters}\n\n"
            f"## 选项\n{options_text}"
        )
        if question.get("doc_ids"):
            user_content += f"\n\n相关文档：{', '.join(question['doc_ids'])}"
        user_content += f"\n\n## 初步检索结果（BM25）\n{evidence_text}"

        if is_calculation_question(question):
            system_prompt, user_prompt = build_calculation_prompt(question, evidence_text)
            raw = self._call_llm(system_prompt, user_prompt, qid)
            final_answer = self.cot.parse_response(raw, answer_format, question=question)
            logger.info(f"  [{qid}] 计算题答案: {final_answer or '(未解析)'}")
            return {
                "qid": qid,
                "answer": final_answer,
                "raw_response": raw,
                "evidence": initial_evidence_parts,
            }

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        # ── Phase 2: 工具调用循环（最多3次） ──
        MAX_ROUNDS = 3
        tool_history = []
        api_params = self.model_config.get("api_params", {})
        model = self._reasoning_model()

        for round_idx in range(MAX_ROUNDS):
            response, tool_calls = self.llm_client.chat_with_tools(
                messages=messages,
                tools=[FIND_TOOL_DEFINITION],
                model=model,
                temperature=api_params.get("temperature", 0.0),
                max_tokens=api_params.get("max_tokens", 4096),
                enable_thinking=api_params.get("enable_thinking", False),
            )

            # 记录 token
            if hasattr(response, "usage") and response.usage:
                self.token_tracker.record(qid, TokenUsage(
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                ))

            # ── 情景A：模型没有调用工具 → 输出最终答案 ──
            if not tool_calls:
                content = response.content or ""
                final_answer = self.cot.parse_response(content, answer_format, question=question)
                logger.info(f"  [{qid}] 最终答案: {final_answer or '(未解析)'}")
                return {
                    "qid": qid,
                    "answer": final_answer or content.strip()[:50],
                    "raw_response": content,
                    "evidence": initial_evidence_parts,
                    "tool_history": tool_history,
                }

            # ── 情景B：模型调用了工具 → 逐个执行 ──
            assistant_msg = {
                "role": "assistant",
                "content": response.content or None,
            }
            tool_call_list = []
            for tc in tool_calls:
                tool_call_list.append({
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                })
            assistant_msg["tool_calls"] = tool_call_list
            messages.append(assistant_msg)

            for tc in tool_calls:
                if tc["name"] != "find":
                    logger.warning(f"  [{qid}] 未知工具: {tc['name']}")
                    continue

                try:
                    params = json.loads(tc["arguments"]) if isinstance(tc["arguments"], str) else tc["arguments"]
                except json.JSONDecodeError:
                    params = {"query": str(tc.get("arguments", ""))}

                if not params.get("doc_ids") and question.get("doc_ids"):
                    params["doc_ids"] = question["doc_ids"]

                logger.info(f"  [{qid}] 搜索({round_idx+1}/{MAX_ROUNDS}): \"{params.get('query', '')}\"")
                result = self.find_tool.execute(params) if self.find_tool else "未找到匹配结果"

                tool_history.append({
                    "tool": "find",
                    "params": dict(params),
                    "result_length": len(result),
                })

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                })

            # 继续下一轮

        # ── Phase 3: 超出轮次 → 强制无 tools 推理 ──
        logger.warning(f"  [{qid}] 工具调用轮次耗尽，强制作答")
        messages.append({
            "role": "user",
            "content": (
                "搜索轮次已用完。请基于以上所有证据，直接输出逐项推理和 FINAL_ANSWER。"
                f"必须覆盖这些选项且每个选项恰好判断一次：{option_letters}。"
                "多选题只选择 CONFIRMED_CORRECT 的选项；证据不足标记为 EVIDENCE_GAP，不选。"
            )
        })

        final_response = self.llm_client.chat(
            messages=messages,
            model=model,
            temperature=api_params.get("temperature", 0.0),
            max_tokens=api_params.get("max_tokens", 4096),
        )
        if hasattr(final_response, "usage") and final_response.usage:
            self.token_tracker.record(qid, TokenUsage(
                prompt_tokens=final_response.usage.prompt_tokens,
                completion_tokens=final_response.usage.completion_tokens,
            ))

        content = final_response.content or ""
        final_answer = self.cot.parse_response(content, answer_format, question=question)
        logger.info(f"  [{qid}] 强制答案: {final_answer or '(未解析)'}")
        return {
            "qid": qid,
            "answer": final_answer or content.strip()[:50],
            "raw_response": content,
            "evidence": initial_evidence_parts,
            "tool_history": tool_history,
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
