from app.graph import build_graph, qa_node


def _print_items(value) -> None:
    items = value if isinstance(value, list) else ([value] if value else ["N/A"])
    for item in items:
        print(f"- {item}")


def print_briefing(briefing: dict) -> None:
    authors = briefing.get("authors", [])
    authors_text = ", ".join(authors) if isinstance(authors, list) else str(authors)

    print("\n" + "=" * 60)
    print("EXECUTIVE PAPER BRIEFING")
    print("=" * 60)
    print(f"Title:     {briefing.get('title', 'N/A')}")
    print(f"Authors:   {authors_text}")
    print(f"arXiv ID:  {briefing.get('arxiv_id', 'N/A')}")
    print(f"Published: {briefing.get('published', 'N/A')}")
    print(f"Link:      {briefing.get('link', 'N/A')}")

    print(f"\nWhy it matters:\n{briefing.get('why_it_matters', 'N/A')}")
    print(f"\nProblem statement:\n{briefing.get('problem_statement', 'N/A')}")

    for label, key in [
        ("Method / approach", "method"),
        ("Key results / claims", "key_results"),
        ("Limitations", "limitations"),
        ("Suggested follow-up questions", "follow_up_questions"),
    ]:
        print(f"\n{label}:")
        _print_items(briefing.get(key))

    print("=" * 60)


def main() -> None:
    print("arXiv Paper Digest & QA Agent")
    user_query = input("\nEnter a research topic or arXiv ID/URL:\n> ").strip()
    if not user_query:
        print("Please enter a valid topic or arXiv ID.")
        return

    state = build_graph().invoke({"user_query": user_query, "conversation_history": []})
    if state.get("error"):
        print(f"\nError: {state['error']}")
        return

    if state.get("briefing"):
        print_briefing(state["briefing"])

    print("\nQA mode (type 'exit' to quit)")
    while True:
        question = input("\nQuestion:\n> ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue

        state = qa_node({**state, "question": question})
        if state.get("error"):
            print(f"\nQA error: {state['error']}")
            continue

        print(f"\nAnswer:\n{state.get('answer', 'No answer generated.')}")


if __name__ == "__main__":
    main()
