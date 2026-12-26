"""Does search find the right document for our test questions?

    python eval/check_retrieval.py            # compare plain embedding search with the backend
    python eval/check_retrieval.py --min 0.8  # exit with an error below 80 %, used in CI

The first run needs the embedding model and stores the question vectors in
eval/question_vectors.npz. Commit that file and CI can run without the model.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from backend.retrieval import Retriever, asks_for_opinions, without_plan_name  # noqa: E402

QUESTIONS = Path("stek_task4_5_master_ground_truth.json")
VECTORS = Path("eval/question_vectors.npz")
K = 5


def load_vectors(texts):
    if VECTORS.exists():
        with np.load(VECTORS) as saved:
            known = dict(zip(saved["texts"].tolist(), saved["vectors"]))
        if all(t in known for t in texts):
            return known
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("intfloat/multilingual-e5-base")
    vectors = model.encode(texts, normalize_embeddings=True)
    np.savez_compressed(VECTORS, texts=np.array(texts), vectors=vectors)
    return dict(zip(texts, vectors))


def score(questions, search):
    documents, passages = [], []
    for q in questions:
        hits = search(q["question"])
        wanted_docs = {c["document_id"] for c in q["relevant_chunks"]}
        wanted_chunks = {c["chunk_uid"] for c in q["relevant_chunks"]}
        documents.append(len(wanted_docs & {h["document_id"] for h in hits}) / len(wanted_docs))
        passages.append(bool(wanted_chunks & {h["chunk_uid"] for h in hits}))
    return np.mean(documents), np.mean(passages)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min", type=float, default=0, help="lowest accepted share of right documents")
    args = parser.parse_args()

    questions = [q for q in json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"] if q.get("relevant_chunks")]
    texts = {f"query: {q['question']}" for q in questions}
    texts |= {f"query: {without_plan_name(q['question'])}" for q in questions}
    vectors = load_vectors(sorted(texts))
    retriever = Retriever(vectors.__getitem__)

    def plain(question):
        best = np.argsort(-retriever.embedding_scores(question))[:K]
        return [retriever.chunks[i] for i in best]

    def backend(question):
        return retriever.search(question, K, citizens=asks_for_opinions(question))

    names_plan = [q for q in questions if "STEK" in q["question"]]
    others = [q for q in questions if "STEK" not in q["question"]]
    print(f"{'':22}{'right document':>16}{'right passage':>16}")
    for name, search in (("embeddings only", plain), ("backend", backend)):
        for label, group in (("all", questions), ("names the STEK", names_plan), ("other", others)):
            found, passage = score(group, search)
            print(f"{name if label == 'all' else '  ' + label:22}{found:16.0%}{passage:16.0%}")

    if score(questions, backend)[0] < args.min:
        sys.exit(f"below the minimum of {args.min:.0%}")


if __name__ == "__main__":
    main()
