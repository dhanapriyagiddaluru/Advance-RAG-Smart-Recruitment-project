import json
import os
import re
import numpy as np

from embedder import create_embeddings
from query_rewriter import rewrite_query
from reranker import rerank_chunks


SKILL_PATTERNS = {
    "Core Java": ["core java", "java"],
    "OOPs": ["oops", "oop", "object oriented", "object-oriented"],
    "Spring Boot": ["spring boot"],
    "REST API": ["rest api", "rest apis", "restful api"],
    "MySQL": ["mysql"],
    "HTML": ["html"],
    "CSS": ["css"],
    "JavaScript": ["javascript", "js"],
    "GitHub": ["github", "git"],
    "Postman": ["postman"],
    "Python": ["python"],
    "SQL": ["sql"],
    "Machine Learning": ["machine learning", "ml"],
    "NLP": ["nlp", "natural language processing"],
    "NumPy": ["numpy"],
    "Pandas": ["pandas"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "TensorFlow": ["tensorflow"],
    "Keras": ["keras"],
    "OpenCV": ["opencv"],
    "MediaPipe": ["mediapipe"]
}


def load_index():
    with open("storage/chunks.json", "r", encoding="utf-8") as file:
        chunks = json.load(file)

    embeddings = np.load("storage/embeddings.npy")

    return chunks, embeddings


def is_job_file(filename):
    filename = filename.lower()
    return "job" in filename or "description" in filename


def is_resume_file(filename):
    filename = filename.lower()
    return "resume" in filename or filename.endswith(".pdf")


def cosine_similarity(query_embedding, document_embeddings):
    query_embedding = np.array(query_embedding)

    query_norm = np.linalg.norm(query_embedding)
    document_norms = np.linalg.norm(document_embeddings, axis=1)

    if query_norm == 0:
        query_norm = 1e-10

    document_norms = np.where(document_norms == 0, 1e-10, document_norms)

    scores = np.dot(document_embeddings, query_embedding) / (
        document_norms * query_norm
    )

    return scores


def extract_skills(text):
    found_skills = set()
    text_lower = text.lower()

    for skill_name, keywords in SKILL_PATTERNS.items():
        for keyword in keywords:
            pattern = r"\b" + re.escape(keyword.lower()) + r"\b"

            if re.search(pattern, text_lower):
                found_skills.add(skill_name)
                break

    return found_skills


def get_full_resume_and_job_text():
    chunks, embeddings = load_index()

    resume_text = ""
    job_text = ""

    for chunk in chunks:
        filename = chunk.get("filename", "")
        text = chunk.get("text", "")

        if is_job_file(filename):
            job_text += text + "\n"

        if is_resume_file(filename):
            resume_text += text + "\n"

    return resume_text, job_text


def analyze_skills():
    resume_text, job_text = get_full_resume_and_job_text()

    job_skills = extract_skills(job_text)
    resume_skills = extract_skills(resume_text)

    matched_skills = sorted(job_skills.intersection(resume_skills))
    missing_skills = sorted(job_skills.difference(resume_skills))
    additional_skills = sorted(resume_skills.difference(job_skills))

    if len(job_skills) == 0:
        match_score = 0
    else:
        match_score = round((len(matched_skills) / len(job_skills)) * 100)

    if match_score >= 80:
        decision = "Strong Match"
    elif match_score >= 65:
        decision = "Suitable"
    elif match_score >= 45:
        decision = "Partially Suitable"
    else:
        decision = "Not Suitable"

    return {
        "job_skills": sorted(job_skills),
        "resume_skills": sorted(resume_skills),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "additional_skills": additional_skills,
        "match_score": match_score,
        "decision": decision
    }


def skills_to_text(items, empty_text="No major missing skills found."):
    if len(items) == 0:
        return empty_text

    return ", ".join(items)


def retrieve_candidate_chunks(rewritten_query, top_k=4):
    chunks, document_embeddings = load_index()

    query_embedding = create_embeddings([rewritten_query])[0]
    scores = cosine_similarity(query_embedding, document_embeddings)

    scored_chunks = []

    for index, chunk in enumerate(chunks):
        chunk_copy = chunk.copy()
        chunk_copy["score"] = float(scores[index])
        scored_chunks.append(chunk_copy)

    scored_chunks = sorted(
        scored_chunks,
        key=lambda x: x["score"],
        reverse=True
    )

    return scored_chunks[:top_k]


def ensure_resume_and_job_chunks(chunks):
    all_chunks, embeddings = load_index()

    selected = chunks.copy()

    has_job = any(is_job_file(chunk.get("filename", "")) for chunk in selected)
    has_resume = any(is_resume_file(chunk.get("filename", "")) for chunk in selected)

    if not has_job:
        for chunk in all_chunks:
            if is_job_file(chunk.get("filename", "")):
                chunk_copy = chunk.copy()
                chunk_copy["score"] = 0
                chunk_copy["rerank_score"] = 0
                selected.append(chunk_copy)
                break

    if not has_resume:
        for chunk in all_chunks:
            if is_resume_file(chunk.get("filename", "")):
                chunk_copy = chunk.copy()
                chunk_copy["score"] = 0
                chunk_copy["rerank_score"] = 0
                selected.append(chunk_copy)
                break

    return selected


def generate_direct_answer(question, analysis):
    question_lower = question.lower()

    matched_text = skills_to_text(
        analysis["matched_skills"],
        "No matched skills found."
    )

    missing_text = skills_to_text(
        analysis["missing_skills"],
        "No major missing skills found."
    )

    additional_text = skills_to_text(
        analysis["additional_skills"],
        "No additional skills found."
    )

    if "missing" in question_lower or "lack" in question_lower or "improve" in question_lower:
        if len(analysis["missing_skills"]) == 0:
            return f"""
No major missing skills found.

The resume already matches the required Java Developer skills such as {matched_text}.

Source files used: job_description.txt and Dhanapriya_Resume.pdf.
""".strip()

        return f"""
Missing Skills:
{missing_text}

Source files used: job_description.txt and Dhanapriya_Resume.pdf.
""".strip()

    if "suitable" in question_lower or "shortlist" in question_lower or "select" in question_lower:
        return f"""
Decision:
{analysis["decision"]}

Match Score:
{analysis["match_score"]}%

Reason:
The resume matches the required Java Developer skills such as {matched_text}.

Final Recommendation:
The candidate is suitable for the Java Developer role.

Source files used: job_description.txt and Dhanapriya_Resume.pdf.
""".strip()

    if "score" in question_lower or "percentage" in question_lower or "how much match" in question_lower:
        return f"""
Match Score:
{analysis["match_score"]}%

Matched Skills:
{matched_text}

Source files used: job_description.txt and Dhanapriya_Resume.pdf.
""".strip()

    if "matching" in question_lower or "matched" in question_lower or "match skills" in question_lower:
        return f"""
Matched Skills:
{matched_text}

Additional Resume Skills:
{additional_text}

Source files used: job_description.txt and Dhanapriya_Resume.pdf.
""".strip()

    if "project" in question_lower or "projects" in question_lower:
        return """
The resume contains project-related information from the uploaded resume document. 
Please check the retrieved sources below for project evidence.

Source files used: Dhanapriya_Resume.pdf.
""".strip()

    return f"""
Advanced RAG analysis completed.

Decision:
{analysis["decision"]}

Match Score:
{analysis["match_score"]}%

Matched Skills:
{matched_text}

Missing Skills:
{missing_text}

Additional Resume Skills:
{additional_text}

Source files used: job_description.txt and Dhanapriya_Resume.pdf.
""".strip()


def generate_answer(question):
    top_k = int(os.getenv("TOP_K", 4))
    rerank_top_n = int(os.getenv("RERANK_TOP_N", 2))

    analysis = analyze_skills()

    rewritten_query = rewrite_query(question)

    candidate_chunks = retrieve_candidate_chunks(
        rewritten_query,
        top_k=top_k
    )

    reranked_chunks = rerank_chunks(
        rewritten_query,
        candidate_chunks,
        top_n=rerank_top_n
    )

    final_chunks = ensure_resume_and_job_chunks(reranked_chunks)

    answer = generate_direct_answer(question, analysis)

    sources = []

    for chunk in final_chunks:
        sources.append({
            "filename": chunk.get("filename", "Unknown File"),
            "chunk_id": chunk.get("chunk_id", "N/A"),
            "score": round(chunk.get("score", 0), 3),
            "rerank_score": round(chunk.get("rerank_score", 0), 3),
            "preview": chunk.get("text", "")[:180].replace("\n", " ")
        })

    return answer, sources
