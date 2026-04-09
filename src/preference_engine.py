from src.repository import load_read_books, get_read_titles


def normalize_text_list(values: list[str]) -> list[str]:
    normalized = []
    for value in values:
        cleaned_value = value.strip()
        if cleaned_value:
            normalized.append(cleaned_value)
    return normalized


def extract_user_preferences() -> dict:
    read_books = load_read_books()

    genre_scores = {}
    theme_scores = {}
    author_scores = {}
    liked_titles = []

    for book in read_books:
        rating = int(book.get("rating", 3))
        liked = bool(book.get("liked", False))

        # Higher weight for books the user liked
        weight = rating
        if liked:
            weight += 2
            liked_titles.append(book["title"])

        genres = normalize_text_list(book.get("genres", []))
        themes = normalize_text_list(book.get("themes", []))
        author = book.get("author", "").strip()

        for genre in genres:
            genre_scores[genre] = genre_scores.get(genre, 0) + weight

        for theme in themes:
            theme_scores[theme] = theme_scores.get(theme, 0) + weight

        if author:
            author_scores[author] = author_scores.get(author, 0) + weight

    top_genres = sorted(genre_scores, key=genre_scores.get, reverse=True)[:5]
    top_themes = sorted(theme_scores, key=theme_scores.get, reverse=True)[:5]
    top_authors = sorted(author_scores, key=author_scores.get, reverse=True)[:5]

    return {
        "top_genres": top_genres,
        "top_themes": top_themes,
        "top_authors": top_authors,
        "liked_titles": liked_titles[-5:],
        "read_titles": get_read_titles()
    }


def score_candidate_book(book: dict, preferences: dict) -> int:
    score = 0

    title = book.get("title", "").strip().lower()
    author = book.get("author", "").strip()
    genres = normalize_text_list(book.get("genres", []))
    themes = normalize_text_list(book.get("themes", []))

    # Do not recommend books the user has already read
    if title in preferences["read_titles"]:
        return -1000

    # Bonus for preferred genres
    for genre in genres:
        if genre in preferences["top_genres"]:
            score += 3

    # Bonus for preferred themes
    for theme in themes:
        if theme in preferences["top_themes"]:
            score += 2

    # Bonus for preferred authors
    if author in preferences["top_authors"]:
        score += 2

    return score


def rerank_candidates(candidates: list[dict]) -> list[dict]:
    preferences = extract_user_preferences()

    scored_candidates = []
    for candidate in candidates:
        score = score_candidate_book(candidate, preferences)
        candidate_with_score = candidate.copy()
        candidate_with_score["preference_score"] = score
        scored_candidates.append(candidate_with_score)

    scored_candidates.sort(
        key=lambda item: item["preference_score"],
        reverse=True
    )

    return scored_candidates