"""
IO 工具：JSON/CSV 读写、题目加载、答案保存
"""
import json
import csv
from pathlib import Path


def load_json(file_path: str) -> dict | list:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict | list, file_path: str, indent: int = 2):
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_questions(questions_dir: str, split: str = "A") -> list[dict]:
    """加载指定组别的题目"""
    questions_path = Path(questions_dir) / f"group_{split.lower()}"
    questions = []
    if questions_path.exists():
        for json_file in sorted(questions_path.glob("*.json")):
            data = load_json(str(json_file))
            items = data if isinstance(data, list) else [data]
            for idx, item in enumerate(items, start=1):
                if "qid" not in item or not item.get("qid"):
                    item["qid"] = f"{split.lower()}_{json_file.stem}_{idx:03d}"
                questions.append(item)
    return questions


def save_answer_csv(
    answers: dict[str, str],
    token_rows: list[dict],
    output_path: str,
):
    """生成符合提交格式的 answer.csv"""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "qid", "answer", "prompt_tokens", "completion_tokens", "total_tokens"
        ])
        writer.writeheader()
        writer.writerow(token_rows[0])  # summary 行
        token_by_qid = {row["qid"]: row for row in token_rows[1:]}
        for qid, answer in answers.items():
            row = token_by_qid.get(qid, {
                "qid": qid,
                "answer": "",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }).copy()
            row["answer"] = answer
            writer.writerow(row)


def load_document_metadata(metadata_dir: str) -> list[dict]:
    """加载文档元数据"""
    metadata_path = Path(metadata_dir)
    docs = []
    if metadata_path.exists():
        for json_file in sorted(metadata_path.glob("*.json")):
            docs.append(load_json(str(json_file)))
    return docs
