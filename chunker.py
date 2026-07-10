def create_chunks(documents, chunk_size=700, overlap=150):
    chunks = []

    for document in documents:
        filename = document["filename"]
        text = document["text"]

        start = 0
        chunk_id = 1

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            chunks.append({
                "filename": filename,
                "chunk_id": chunk_id,
                "text": chunk_text
            })

            start = end - overlap
            chunk_id += 1

    return chunks
