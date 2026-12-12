"""Record what retrieval returns on the golden questions, for tests/test_rag_regression.py.

First recorded on the pre-move code (step 1), so the test proves that moving the RAG into src/rag/ changed nothing.
Run it again only when the corpus changes on purpose (the test then skips with a message), from the project root:
    uv run python -m tests.record_retrieval_baseline
"""
import json

from src.rag import config
from src.rag.retrieve import retrieve

OUT = config.ROOT / "tests" / "fixtures" / "retrieval_baseline.json"
FIELDS = ("id", "source", "page_start", "page_end", "section", "score")
FLAGS = ("USE_HYBRID", "USE_RERANK", "RERANK_REORDER", "MAX_PARENTS")


def main():
    golden = json.loads((config.ROOT / "eval" / "golden.json").read_text(encoding="utf-8"))
    manifest = json.loads((config.INDEX_DIR / "manifest.json").read_text(encoding="utf-8"))
    questions = [{"id": q["id"], "question": q["question"],
                  "parents": [{f: p[f] for f in FIELDS} for p in retrieve(q["question"])[0]]}
                 for q in golden["answerable"] + golden["unanswerable"]]
    baseline = {"corpus_version": manifest["corpus_version"], "config": {f: getattr(config, f) for f in FLAGS},
                "questions": questions}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(baseline, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(questions)} questions -> {OUT.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
