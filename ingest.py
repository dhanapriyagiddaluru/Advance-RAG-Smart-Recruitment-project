import os
import json
import numpy as np

from loader import load_documents
from chunker import create_chunks
from embedder import create_embeddings


def main():
    print("Loading documents...")

    documents = load_documents("data/docs")

    if len(documents) == 0:
        print("No documents found in data/docs folder.")
        return

    print(f"Loaded {len(documents)} document(s).")

    print("Creating chunks...")
    chunks = create_chunks(documents)

    print(f"Created {len(chunks)} chunks.")

    print("Creating embeddings...")
    texts = [chunk["text"] for chunk in chunks]
    embeddings = create_embeddings(texts)

    os.makedirs("storage", exist_ok=True)

    with open("storage/chunks.json", "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4)

    np.save("storage/embeddings.npy", embeddings)

    print("Ingestion completed successfully.")
    print("Saved chunks to storage/chunks.json")
    print("Saved embeddings to storage/embeddings.npy")


if __name__ == "__main__":
    main()