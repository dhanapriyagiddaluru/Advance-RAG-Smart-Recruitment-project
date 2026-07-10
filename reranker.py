import re


def clean_words(text):
    text = text.lower()
    words = re.findall(r"[a-zA-Z0-9+#.]+", text)
    return set(words)


def keyword_overlap_score(query, chunk_text):
    """
    Calculates how many query words are present in the chunk.
    """

    query_words = clean_words(query)
    chunk_words = clean_words(chunk_text)

    if len(query_words) == 0:
        return 0

    overlap = query_words.intersection(chunk_words)

    return len(overlap) / len(query_words)


def file_type_boost(question, filename):
    """
    Gives extra score to important files based on question type.
    """

    question = question.lower()
    filename = filename.lower()

    boost = 0

    if "missing" in question or "suitable" in question or "match" in question:
        if "job" in filename or "description" in filename:
            boost += 0.15

        if "resume" in filename or filename.endswith(".pdf"):
            boost += 0.15

    if "project" in question:
        if "resume" in filename or filename.endswith(".pdf"):
            boost += 0.20

    return boost


def rerank_chunks(question, chunks, top_n=3):
    """
    Reranking improves retrieval quality.
    It uses:
    1. Vector similarity score
    2. Keyword overlap score
    3. File type boost
    """

    reranked_chunks = []

    for chunk in chunks:
        text = chunk.get("text", "")
        filename = chunk.get("filename", "")

        vector_score = float(chunk.get("score", 0))
        keyword_score = keyword_overlap_score(question, text)
        boost = file_type_boost(question, filename)

        final_score = (
            0.70 * vector_score
            + 0.20 * keyword_score
            + 0.10 * boost
        )

        chunk_copy = chunk.copy()
        chunk_copy["rerank_score"] = final_score

        reranked_chunks.append(chunk_copy)

    reranked_chunks = sorted(
        reranked_chunks,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_chunks[:top_n]
