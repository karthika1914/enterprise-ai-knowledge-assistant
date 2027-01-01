"""Compare embedding models on a small hand-made question set.

This is a seed of the Phase 9 evaluation. Run from the project root with:
    python -m evaluation.compare_embeddings
"""

from app.ingestion.chunking import chunk_pages
from app.ingestion.cleaning import clean_pages
from app.ingestion.pdf_loader import extract_pages
from app.retrieval.embeddings import Embedder

PDF_PATH = "data/uploads/enterprise.pdf"

# (question, set of pages that contain the answer)
QUESTIONS = [
    ("How many problems were set aside as a test set?", {5, 16}),
    ("Which two models were studied in the experiments?", {5, 16}),
    ("What is privileged context?", {1, 3, 5}),
    ("What does effort elasticity measure?", {9}),
    ("What is pointwise V-information?", {2, 7}),
    ("How many nodes do the synthetic shortest-path graphs have?", {6, 21}),
    ("Which benchmarks were used to test safety?", {11, 38, 39}),
    ("What learning rate was used for training?", {17}),
    ("What is budget forcing?", {10, 11, 36}),
    ("How strongly does teacher rollout length correlate with student rollout length?", {6}),
    ("What happens to the accuracy of RC and RU on the hardest ZebraLogic puzzles?", {4, 6, 24, 29}),
]
OFF_TOPIC_QUESTION = "What is the company's annual leave policy?"

MODELS = [
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
]


def evaluate(model_name, chunks):
    embedder = Embedder(model_name)
    tokenizer = embedder.model.tokenizer
    limit = embedder.model.max_seq_length
    too_long = sum(1 for c in chunks if len(tokenizer(c.text)["input_ids"]) > limit)

    vectors = embedder.embed_documents([c.text for c in chunks])

    ranks, top_scores = [], []
    for question, expected_pages in QUESTIONS:
        scores = vectors @ embedder.embed_query(question)
        order = scores.argsort()[::-1]
        top_scores.append(float(scores[order[0]]))
        rank = next(
            (r for r, i in enumerate(order, start=1) if chunks[i].page_number in expected_pages),
            len(chunks) + 1,
        )
        ranks.append(rank)

    n = len(ranks)
    off_topic_scores = vectors @ embedder.embed_query(OFF_TOPIC_QUESTION)
    return {
        "model": model_name,
        "token_limit": limit,
        "chunks_over_limit": too_long,
        "hit@1": sum(r <= 1 for r in ranks) / n,
        "hit@3": sum(r <= 3 for r in ranks) / n,
        "hit@5": sum(r <= 5 for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks) / n,
        "lowest_on_topic_top1": min(top_scores),
        "off_topic_top1": float(off_topic_scores.max()),
        "ranks": ranks,
    }


def main():
    pages = clean_pages(extract_pages(PDF_PATH, doc_id="eval"))
    chunks = chunk_pages(pages)
    print(f"{len(chunks)} chunks, {len(QUESTIONS)} questions\n")

    for model_name in MODELS:
        result = evaluate(model_name, chunks)
        print("=" * 60)
        print(result["model"])
        print(f"  token limit: {result['token_limit']} | chunks over limit: {result['chunks_over_limit']}")
        print(f"  hit@1 {result['hit@1']:.2f} | hit@3 {result['hit@3']:.2f} | hit@5 {result['hit@5']:.2f} | MRR {result['mrr']:.3f}")
        print(f"  lowest on-topic top-1 score: {result['lowest_on_topic_top1']:.3f}")
        print(f"  off-topic top-1 score:       {result['off_topic_top1']:.3f}")
        print(f"  rank of first correct page per question: {result['ranks']}")


if __name__ == "__main__":
    main()