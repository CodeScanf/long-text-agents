#!/usr/bin/env python
"""单题测试工具：加载索引 → 检索 → 调用 LLM → 输出答案"""
import sys, pickle, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv; load_dotenv()
from src.utils.config_loader import load_config, get_model_config
from src.utils.io_utils import load_questions
from src.indexing.retriever import Retriever
from src.agent.llm_client import QwenClient
from src.agent.reasoning.chain_of_thought import ChainOfThought
from src.agent.reasoning.calculator import is_calculation_question, build_calculation_prompt
from src.agent.context_manager import ContextManager

def test_one(qid: str, config, index, retriever, ctx, cot, client):
    questions = {q['qid']: q for q in load_questions(config['paths']['questions'], 'A')}
    q = questions.get(qid)
    if not q:
        print(f'{qid}: NOT FOUND'); return None

    fmt = q.get('answer_format', 'mcq')
    print(f'=== {qid} ({fmt}) domain={q.get("domain","?")} ===')
    print(f'Q: {q["question"]}')
    for k, v in q.get('options', {}).items():
        print(f'  {k}: {v}')

    chunks = retriever.retrieve_for_question(q)
    chunks = ctx.fit_evidence_to_window(chunks)
    evidence = ctx.merge_evidence(chunks)
    print(f'Evidence: {len(chunks)} chunks, ~{len(evidence)} chars')

    if is_calculation_question(q):
        sys_p, user_p = build_calculation_prompt(q, evidence)
        tag = '[CALC]'
    else:
        sys_p, user_p = cot.build_prompt(q, evidence)
        tag = '[COT]'

    resp = client.chat(
        messages=[{'role': 'system', 'content': sys_p}, {'role': 'user', 'content': user_p}],
        model='qwen3.6-plus', temperature=0.0, max_tokens=4096
    )

    answer = cot.parse_response(resp.content, fmt, question=q)
    print(f'\n--- LLM Response {tag} ({resp.completion_tokens} tokens) ---')
    print(resp.content[:1200])
    if len(resp.content) > 1200:
        print(f'... ({len(resp.content)} chars total)')
    print(f'\n>>> ANSWER: "{answer}"')
    print(f'Tokens: p={resp.prompt_tokens} c={resp.completion_tokens}')
    return answer

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python script/test_single_question.py <qid> [qid2 ...]')
        sys.exit(1)

    config = load_config()
    model_config = get_model_config()
    with open('output/index/keyword_index.pkl', 'rb') as f:
        index = pickle.load(f)
    client = QwenClient(api_key=os.environ.get('DASHSCOPE_API_KEY', ''), rpm=120, max_concurrent=5)
    retriever = Retriever(
        index, config['retrieval'],
        llm_client=client, model_config=model_config,
    )
    ctx = ContextManager(config['agent']['memory'])
    cot = ChainOfThought(config['agent']['reasoning'])

    for qid in sys.argv[1:]:
        test_one(qid, config, index, retriever, ctx, cot, client)
        print('\n' + '='*60 + '\n')
