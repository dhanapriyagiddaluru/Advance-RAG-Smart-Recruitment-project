def rewrite_query(question):
    """
    Query rewriting improves the user's question before retrieval.
    This is an Advanced RAG feature.
    """

    question_lower = question.lower().strip()

    if "missing" in question_lower or "lack" in question_lower or "improve" in question_lower:
        return (
            "Compare the job description required skills with the resume skills "
            "and identify skills that are required in the job description but missing in the resume."
        )

    if "suitable" in question_lower or "shortlist" in question_lower or "select" in question_lower:
        return (
            "Compare the candidate resume with the job description and decide candidate suitability "
            "based on skills, projects, experience, and job requirements."
        )

    if "match score" in question_lower or "score" in question_lower or "percentage" in question_lower:
        return (
            "Calculate the resume and job description match score based on matched skills "
            "and job requirements."
        )

    if "matching" in question_lower or "matched" in question_lower or "match" in question_lower:
        return (
            "Find the skills that are present in both the resume and the job description."
        )

    if "project" in question_lower or "projects" in question_lower:
        return (
            "Find the projects mentioned in the resume and explain how they are relevant "
            "to the job description."
        )

    if "skill" in question_lower or "skills" in question_lower:
        return (
            "Extract skills from the resume and compare them with the job description required skills."
        )

    return question
