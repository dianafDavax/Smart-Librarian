import json
from pathlib import Path

BOOKS_FILE = Path("data/book_summaries.json")
READ_BOOKS_FILE = Path("data/read_books.json")


# -------------------------
# BOOKS
# -------------------------

def load_books() -> list[dict]:
    if not BOOKS_FILE.exists():
        return []

    try:
        with open(BOOKS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def get_book_by_exact_title(title: str) -> dict | None:
    normalized_title = title.strip().lower()

    for book in load_books():
        if book.get("title", "").strip().lower() == normalized_title:
            return book

    return None


def get_all_book_titles() -> list[str]:
    return [book.get("title", "") for book in load_books() if book.get("title")]

def get_books_by_author(author: str) -> list[dict]:
    normalized_author = author.strip().lower()

    return [
        book for book in load_books()
        if book.get("author", "").strip().lower() == normalized_author
    ]


# -------------------------
# READ BOOKS (USER DATA)
# -------------------------

def load_read_books() -> list[dict]:
    if not READ_BOOKS_FILE.exists():
        return []

    try:
        with open(READ_BOOKS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def save_read_books(read_books: list[dict]) -> None:
    with open(READ_BOOKS_FILE, "w", encoding="utf-8") as f:
        json.dump(read_books, f, ensure_ascii=False, indent=2)


def normalize_read_book(book: dict) -> dict:
    return {
        "title": book.get("title", "").strip(),
        "author": book.get("author", "").strip(),
        "rating": int(book.get("rating", 3)),
        "genres": [g.strip() for g in book.get("genres", []) if g.strip()],
        "themes": [t.strip() for t in book.get("themes", []) if t.strip()],
        "liked": bool(book.get("liked", False)),
        "notes": book.get("notes", "").strip()
    }


def add_read_book(book: dict) -> None:
    normalized_book = normalize_read_book(book)
    read_books = load_read_books()

    existing_titles = {b.get("title", "").strip().lower() for b in read_books}

    if normalized_book["title"].strip().lower() in existing_titles:
        return  # Do not add duplicates

    read_books.insert(0, normalized_book)
    save_read_books(read_books)


def get_read_titles() -> set[str]:
    return {book.get("title", "").strip().lower() for book in load_read_books() if book.get("title")}


# -------------------------
# USER PREFERENCES
# -------------------------

def build_user_preferences() -> dict:
    read_books = load_read_books()

    genre_scores = {}
    theme_scores = {}
    liked_titles = []

    for book in read_books:
        rating = int(book.get("rating", 3))
        weight = max(1, rating)

        if book.get("liked", False):
            liked_titles.append(book.get("title", ""))

        for genre in book.get("genres", []):
            genre_scores[genre] = genre_scores.get(genre, 0) + weight

        for theme in book.get("themes", []):
            theme_scores[theme] = theme_scores.get(theme, 0) + weight

    top_genres = sorted(genre_scores, key=genre_scores.get, reverse=True)[:5]
    top_themes = sorted(theme_scores, key=theme_scores.get, reverse=True)[:5]

    return {
        "top_genres": top_genres,
        "top_themes": top_themes,
        "liked_titles": liked_titles[-5:]
    }