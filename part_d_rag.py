"""RAG over the policy files, with an evaluation."""
import glob
import os
import pandas as pd
import chromadb
import mock_llm
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from llm_client import call_llm

os.makedirs("outputs", exist_ok=True)
THRESHOLD = 0.32
EMBEDDING = "ONNXMiniLM_L6_V2 (Chroma built-in, same model as all-MiniLM-L6-v2)"


def chunk_text(text, size=400, overlap=60):
    """Split text into chunks of size, stepping by size-overlap."""
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build_collection(size=400, overlap=60):
    """Build an in-memory ChromaDB collection from the policy files."""
    client = chromadb.Client()
    name = f"policies-{size}-{overlap}"
    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=ONNXMiniLM_L6_V2(),
    )
    n = 0
    for path in sorted(glob.glob("data/policies/*.txt")):
        filename = os.path.basename(path)
        text = open(path).read()
        for i, chunk in enumerate(chunk_text(text, size=size, overlap=overlap)):
            collection.add(
                ids=[f"{filename}-{i}"],
                documents=[chunk],
                metadatas=[{"file": filename}],
            )
            n += 1
    print(f"chunks: {n} (size={size}, overlap={overlap})")
    return collection


def retrieve(collection, query, k=3):
    """Return the top k chunks as (file, text, similarity) tuples."""
    result = collection.query(query_texts=[query], n_results=k)
    out = []
    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        out.append((meta["file"], doc, 1 - dist))
    return out


def keyword_file(question, files):
    """Keyword baseline: the file sharing the most question words."""
    words = {w.lower().strip(".,?") for w in question.split()} - mock_llm.STOP
    best_file, best_score = None, -1
    for filename, text in files.items():
        text_words = {w.lower().strip(".,?") for w in text.split()}
        score = len(words & text_words)
        if score > best_score:
            best_file, best_score = filename, score
    return best_file


def answer(collection, question):
    """Answer from the retrieved context only, or fall back."""
    top = retrieve(collection, question, k=3)
    if not top or top[0][2] < THRESHOLD:
        return "I don't have enough information to answer that."
    context = "\n".join(f"[{f}]\n{t}" for f, t, _ in top)
    messages = [
        {"role": "system", "content": "POLICY ASSISTANT\nUse only the context to answer the question."},
        {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"},
    ]
    return call_llm(messages)


def answer_ungrounded(question):
    """Answer with no context, to show what grounding adds."""
    messages = [
        {"role": "system", "content": "POLICY ASSISTANT\nAnswer the question."},
        {"role": "user", "content": question},
    ]
    return call_llm(messages)


def evaluate(collection, eval_df, files, label):
    """Run the eval questions and return the results table."""
    mock_llm.reset()
    rows = []
    for row in eval_df.itertuples():
        top = retrieve(collection, row.question, k=3)
        top_files = [f for f, _, _ in top]
        top1_file = top_files[0] if top_files else ""
        top1_sim = top[0][2] if top else 0.0
        kw = keyword_file(row.question, files)
        ans = answer(collection, row.question)
        if pd.isna(row.expected_fact) or row.expected_fact == "":
            contains = ans == "I don't have enough information to answer that."
            correct_top1 = top1_file == ""
            correct_top3 = True
        else:
            contains = str(row.expected_fact).lower() in ans.lower()
            correct_top1 = top1_file == row.expected_file
            correct_top3 = row.expected_file in top_files
        rows.append({
            "question": row.question,
            "expected_file": row.expected_file,
            "top1_file": top1_file,
            "top1_similarity": round(top1_sim, 3),
            "correct_top1": correct_top1,
            "correct_top3": correct_top3,
            "keyword_correct": kw == row.expected_file if not pd.isna(row.expected_file) else False,
            "answer": ans,
            "contains_fact": contains,
        })
    df = pd.DataFrame(rows)
    answerable = df[df["expected_file"].notna() & (df["expected_file"] != "")]
    unanswerable = df[~df.index.isin(answerable.index)]
    print(f"\n{label}:")
    print(f"answerable: top-3 correct {int(answerable['correct_top3'].sum())}/12, "
          f"top-1 correct {int(answerable['correct_top1'].sum())}/12")
    print(f"answerable top-1 similarity: min {answerable['top1_similarity'].min():.3f}, "
          f"max {answerable['top1_similarity'].max():.3f}, mean {answerable['top1_similarity'].mean():.3f}")
    print(f"unanswerable top-1 similarities: {sorted(unanswerable['top1_similarity'].tolist())}")
    print(f"keyword baseline correct: {int(answerable['keyword_correct'].sum())}/12")
    print(f"grounded answers containing the fact: {int(answerable['contains_fact'].sum())}/12")
    print(f"unanswerable fallback: {int(unanswerable['contains_fact'].sum())}/4")
    return df


def main():
    print(f"embedding: {EMBEDDING}")
    eval_df = pd.read_csv("data/raw/policy_eval.csv")
    files = {}
    for path in sorted(glob.glob("data/policies/*.txt")):
        files[os.path.basename(path)] = open(path).read()

    # main run: chunks 400 / overlap 60
    mock_llm.reset()
    collection = build_collection(size=400, overlap=60)
    df = evaluate(collection, eval_df, files, "chunks 400/60")
    answerable = df[df["expected_file"].notna() & (df["expected_file"] != "")]
    unanswerable = df[~df.index.isin(answerable.index)]
    margin = answerable["top1_similarity"].min() - unanswerable["top1_similarity"].max()
    print(f"threshold {THRESHOLD}, margin {margin:.3f} "
          f"(min answerable {answerable['top1_similarity'].min():.3f} - "
          f"max unanswerable {unanswerable['top1_similarity'].max():.3f})")

    # ungrounded comparison
    mock_llm.reset()
    ungrounded = [answer_ungrounded(q) for q in eval_df["question"][:12]]
    print(f"\nungrounded answers: {len(set(ungrounded))} distinct answer(s)")
    print(f"ungrounded example: {ungrounded[0]}")

    df.to_csv("outputs/rag_eval.csv", index=False)
    print(f"\nsaved: outputs/rag_eval.csv, {len(df)} rows")

    # comparison: chunks 200 / overlap 30
    collection2 = build_collection(size=200, overlap=30)
    df2 = evaluate(collection2, eval_df, files, "chunks 200/30")


if __name__ == "__main__":
    main()