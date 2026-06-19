from backend.rag_engine import get_response


def main():
    print("Code Chat Test (type your question, or 'exit' to quit)")
    print("-" * 50)

    while True:
        query = input("\nQuestion: ")
        if query.lower() in ["exit", "quit"]:
            break

        print("Thinking...")
        answer = get_response(query)
        print(f"\nAnswer:\n{answer}")


if __name__ == "__main__":
    main()