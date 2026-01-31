from rag_agent import RagAgent


def main() -> None:
    agent = RagAgent()

    print("RAG agent готов. Вставь сообщение (можно с URL) и нажми Enter.\n")
    message = input("> ").strip()
    if not message:
        return

    answer = agent.answer(message)
    print("\n---\n")
    print(answer)


if __name__ == "__main__":
    main()
