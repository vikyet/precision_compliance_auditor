#!/usr/bin/env python3
"""
Evaluate the RAG pipeline using RAGAS: faithfulness and answer relevancy.
Run after indexing (index_pdfs_qdrant_hybrid.py). Uses existing Qdrant collection.
"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from ragas.embeddings import LlamaIndexEmbeddingsWrapper

from index_pdfs_qdrant_hybrid import (
    PDF_DIR,
    QDRANT_PATH,
    COLLECTION_NAME,
    build_index,
    get_embed_model,
    load_index_from_qdrant,
    query_hybrid,
)


# Default test questions if no file is provided
DEFAULT_QUESTIONS = [
    "What are the main topics or themes covered in the documents?",
    "Summarize the key findings or conclusions.",
    "What definitions or terminology are introduced?",
]


def load_questions(path: str | None) -> list[str]:
    """Load questions from a JSON/L JSONL file or return defaults."""
    if not path or not Path(path).is_file():
        return DEFAULT_QUESTIONS
    p = Path(path)
    with open(p) as f:
        if p.suffix.lower() == ".jsonl":
            return [json.loads(line).get("question", line.strip()) for line in f if line.strip()]
        data = json.load(f)
    if isinstance(data, list):
        return [item.get("question", item) if isinstance(item, dict) else str(item) for item in data]
    if isinstance(data, dict) and "questions" in data:
        return data["questions"]
    if isinstance(data, dict) and "question" in data:
        q = data["question"]
        return q if isinstance(q, list) else [q]
    return DEFAULT_QUESTIONS


def run_rag_and_collect(index, questions: list[str], use_reranker: bool = True) -> tuple[list[str], list[str], list[list[str]]]:
    """Run the RAG pipeline for each question; return questions, answers, and contexts."""
    questions_out: list[str] = []
    answers_out: list[str] = []
    contexts_out: list[list[str]] = []
    for q in questions:
        response = query_hybrid(index, q, use_reranker=use_reranker)
        answer = str(response.response) if response.response else ""
        contexts = [node.get_content() for node in (response.source_nodes or [])]
        questions_out.append(q)
        answers_out.append(answer)
        contexts_out.append(contexts)
    return questions_out, answers_out, contexts_out


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline with RAGAS (faithfulness, answer relevancy)")
    parser.add_argument("--questions-file", type=str, default=None, help="JSON/JSONL file with list of questions (or {\"questions\": [...]})")
    parser.add_argument("--qdrant-path", default=QDRANT_PATH, help="Qdrant storage path")
    parser.add_argument("--collection", default=COLLECTION_NAME, help="Qdrant collection name")
    parser.add_argument("--pdf-dir", default=PDF_DIR, help="If --build-index, folder containing PDFs")
    parser.add_argument("--build-index", action="store_true", help="Build index from PDFs instead of loading from Qdrant")
    parser.add_argument("--no-rerank", action="store_true", help="Disable Cohere reranker when running RAG")
    parser.add_argument("--output", type=str, default=None, help="Save evaluation results JSON here")
    parser.add_argument("--show-per-sample", action="store_true", help="Print per-question scores")
    args = parser.parse_args()

    questions = load_questions(args.questions_file)
    print(f"Evaluating {len(questions)} question(s) with RAGAS (faithfulness, answer_relevancy).")

    if args.build_index:
        print("Building index from PDFs...")
        index = build_index(args.pdf_dir, args.qdrant_path, args.collection)
    else:
        print("Loading index from Qdrant...")
        index = load_index_from_qdrant(args.qdrant_path, args.collection)

    print("Running RAG pipeline for each question...")
    questions_list, answers_list, contexts_list = run_rag_and_collect(
        index, questions, use_reranker=not args.no_rerank
    )

    dataset = Dataset.from_dict({
        "question": questions_list,
        "answer": answers_list,
        "contexts": contexts_list,
    })

    # RAGAS answer_relevancy expects embeddings with embed_query/embed_documents (legacy interface).
    # Wrap our LlamaIndex embed model so RAGAS gets the right API.
    ragas_embeddings = LlamaIndexEmbeddingsWrapper(get_embed_model())

    print("Running RAGAS evaluation...")
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        embeddings=ragas_embeddings,
        show_progress=True,
    )

    # Aggregate scores
    scores = result.scores
    avg_f = avg_r = None
    if scores:
        f_scores = [s.get("faithfulness") for s in scores if s.get("faithfulness") is not None]
        r_scores = [s.get("answer_relevancy") for s in scores if s.get("answer_relevancy") is not None]
        avg_f = sum(f_scores) / len(f_scores) if f_scores else None
        avg_r = sum(r_scores) / len(r_scores) if r_scores else None
        print("\n--- RAGAS Results ---")
        print(f"Faithfulness       (avg): {avg_f:.4f}" if avg_f is not None else "Faithfulness: N/A")
        print(f"Answer Relevancy   (avg): {avg_r:.4f}" if avg_r is not None else "Answer Relevancy: N/A")
        if args.show_per_sample:
            for i, s in enumerate(scores):
                print(f"  [{i+1}] faithfulness={s.get('faithfulness')}, answer_relevancy={s.get('answer_relevancy')}")
    else:
        print("No scores returned.")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "faithfulness_avg": avg_f,
            "answer_relevancy_avg": avg_r,
            "per_sample": scores or [],
            "questions": questions_list,
        }
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
