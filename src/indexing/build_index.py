"""
索引构建入口：读取预处理后的文档，构建 BM25 关键词索引
"""
import sys
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.utils.config_loader import load_config
from src.utils.logger import setup_logger
from src.indexing.keyword_index import KeywordIndex

logger = setup_logger(__name__)


def build_index(domain: str | None = None):
    """构建索引并保存"""
    config = load_config()
    retrieval_config = config["retrieval"]

    index = KeywordIndex(retrieval_config["keyword_index"])
    index.build(config["paths"]["processed_data"], domain=domain)

    index_dir = Path("output") / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    with open(index_dir / "keyword_index.pkl", "wb") as f:
        pickle.dump(index, f)
    logger.info(f"索引已保存至: {index_dir / 'keyword_index.pkl'}")
    return index


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="构建关键词索引")
    ap.add_argument("--domain", type=str, default=None)
    args = ap.parse_args()
    build_index(args.domain)
