from src.repository import load_read_books


def format_read_books_for_ui() -> str:
    read_books = load_read_books()

    if not read_books:
        return "You haven't added any read books yet."

    lines = []

    for book in read_books:
        title = book.get("title", "Unknown title")
        author = book.get("author", "Unknown author")
        rating = book.get("rating", "-")

        genres = ", ".join(book.get("genres", [])) if book.get("genres") else "-"
        themes = ", ".join(book.get("themes", [])) if book.get("themes") else "-"
        notes = book.get("notes", "")

        liked = "Yes" if book.get("liked", False) else "No"

        block = f"""
**{title}** by {author}  
Rating: {rating} | Liked: {liked}  
Genres: {genres}  
Themes: {themes}
"""

        if notes:
            block += f"\nNotes: {notes}"

        lines.append(block)

    return "\n\n---\n\n".join(lines)