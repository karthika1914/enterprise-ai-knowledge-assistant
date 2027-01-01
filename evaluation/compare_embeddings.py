
"""Measure retrieval quality by checking whether retrieved chunks contain the answer.

Run from the project root:
    python -m evaluation.compare_embeddings
"""

from app.ingestion.chunking import chunk_pages
from app.ingestion.cleaning import clean_pages
from app.ingestion.pdf_loader import extract_pages
from app.retrieval.embeddings import Embedder

PDF_PATH = "data/uploads/enterprise.pdf"
MODEL = "BAAI/bge-small-en-v1.5"

# (question, pages that mention the answer, phrases identifying correct chunks)
QUESTIONS = [
    (
        "How many problems were set aside as a test set?",
        {5, 16},
        ["We set aside 300 further problems as a test set"],
    ),
    (
        "Which two models were studied in the experiments?",
        {5, 16},
        ["We study two 8B-scale"],
    ),
    (
        "What is privileged context?",
        {1, 3, 5},
        ["a copy which is granted privileged context", "is shown only to the teacher"],
    ),
    (
        "What does effort elasticity measure?",
        {9},
        ["call the slope the effort elasticity"],
    ),
    (
        "What is pointwise V-information?",
        {2, 7},
        [
            "We thus rely on the pointwise V-information",
            "PVI is the number of bits a fixed model gains",
        ],
    ),
    (
        "How many nodes do the synthetic shortest-path graphs have?",
        {6, 21},
        ["We generate 25 undirected, unweighted graphs on 25 nodes"],
    ),
    (
        "Which benchmarks were used to test safety?",
        {11, 38, 39},
        [
            "On JailbreakBench and BeaverTails",
            "JailbreakBench (Chao et al., 2024) collects harmful misuse goals",
        ],
    ),
    (
        "What learning rate was used for training?",
        {17},
        ["Learning rate 2"],
    ),
    (
        "What is budget forcing?",
        {10, 11, 36},
        ["We test this with budget forcing", "we replace the token with"],
    ),
    (
        "How strongly does teacher rollout length correlate with student rollout length?",
        {6},
        ["largely predicts that of the student"],
    ),
    (
        "What happens to the accuracy of RC and RU on the hardest ZebraLogic puzzles?",
        {4, 6, 24, 29},
        ["collapse accuracy from 38% to", "and accuracy from 38% to 5"],
    ),
]


def first_rank(order, is_correct):
    """Return the 1-based rank of the first correct chunk, or None."""
    for rank, index in enumerate(order, start=1):
        if is_correct(index):
            return rank
    return None


def score_ranks(ranks):
    """Calculate Hit@1, Hit@3, Hit@5 and MRR."""
    n = len(ranks)

    hit = lambda k: sum(
        1 for r in ranks if r is not None and r <= k
    ) / n

    mrr = sum(
        1 / r for r in ranks if r is not None
    ) / n

    return hit(1), hit(3), hit(5), mrr


def evaluate(embedder, chunks):
    vectors = embedder.embed_documents([c.text for c in chunks])
    page_ranks, phrase_ranks = [], []

    for question, pages, phrases in QUESTIONS:
        scores = vectors @ embedder.embed_query(question)
        order = scores.argsort()[::-1]

        page_ranks.append(
            first_rank(
                order,
                lambda i: chunks[i].page_number in pages
            )
        )

        phrase_ranks.append(
            first_rank(
                order,
                lambda i: any(
                    p.lower() in chunks[i].text.lower()
                    for p in phrases
                )
            )
        )

    return page_ranks, phrase_ranks


def main():
    raw_pages = extract_pages(PDF_PATH, doc_id="eval")
    embedder = Embedder(MODEL)

    for drop_references in (False, True):
        chunks = chunk_pages(
            clean_pages(
                raw_pages,
                drop_references=drop_references
            )
        )

        page_ranks, phrase_ranks = evaluate(embedder, chunks)

        print("=" * 64)
        print(
            f"Bibliography removed: {drop_references} | "
            f"chunks: {len(chunks)}"
        )

        for label, ranks in (
            ("by page  ", page_ranks),
            ("by phrase", phrase_ranks),
        ):
            h1, h3, h5, mrr = score_ranks(ranks)

            print(
                f"  {label}: hit@1 {h1:.2f} | "
                f"hit@3 {h3:.2f} | hit@5 {h5:.2f} | "
                f"MRR {mrr:.3f}"
            )

        print("  phrase ranks per question:", phrase_ranks)

        missing = [
            q
            for (q, _, _), rank in zip(QUESTIONS, phrase_ranks)
            if rank is None
        ]

        if missing:
            print(
                "  WARNING: no chunk contains the phrase for:",
                missing
            )


if __name__ == "__main__":
    main()
