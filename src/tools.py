from src.repository import get_book_by_exact_title


def get_summary_by_title(title: str) -> str:
    if not title or not title.strip():
        return "No title was provided."

    book = get_book_by_exact_title(title)

    if not book:
        return f"I could not find a summary for the title: {title}"

    summary = book.get("summary")

    if not summary:
        return f"I found the book **{title}**, but it does not have a summary available."

    return summary