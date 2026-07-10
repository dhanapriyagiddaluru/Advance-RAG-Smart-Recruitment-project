from rag import generate_answer


def print_sources(sources):
    print("\nSources Used:")

    for source in sources:
        print(
            f"- {source['filename']} | "
            f"Chunk {source['chunk_id']} | "
            f"Score: {source['score']}"
        )
        print(f"  Preview: {source['preview']}...")


def main():
    print("=" * 60)
    print("AI-Powered Smart Recruitment RAG System")
    print("=" * 60)
    print("Type 'exit' to stop.\n")

    while True:
        question = input("Ask your question: ")

        if question.lower().strip() == "exit":
            print("Thank you!")
            break

        if question.strip() == "":
            print("Please enter a valid question.\n")
            continue

        try:
            answer, sources = generate_answer(question)

            print("\nAnswer:")
            print(answer)

            print_sources(sources)

            print("\n" + "-" * 60 + "\n")

        except Exception as error:
            print("\nError:")
            print(error)
            print("\nPlease check whether you already ran: python ingest.py")
            print("-" * 60 + "\n")


if __name__ == "__main__":
    main()