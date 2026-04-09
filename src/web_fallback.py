import requests


def extract_description(description_field) -> str:
    if isinstance(description_field, str):
        return description_field

    if isinstance(description_field, dict):
        return description_field.get("value", "")

    return ""


def search_book_online(title: str) -> dict | None:
    try:
        search_response = requests.get(
            "https://openlibrary.org/search.json",
            params={
                "title": title,
                "limit": 1
            },
            timeout=15
        )
        search_response.raise_for_status()

        search_data = search_response.json()
        docs = search_data.get("docs", [])

        if not docs:
            return None

        book = docs[0]

        work_key = book.get("key")
        summary = "No summary available."

        if work_key:
            work_response = requests.get(
                f"https://openlibrary.org{work_key}.json",
                timeout=15
            )
            work_response.raise_for_status()

            work_data = work_response.json()
            summary = extract_description(work_data.get("description")) or "No summary available."

        return {
            "title": book.get("title", "Unknown title"),
            "author": ", ".join(book.get("author_name", [])) if book.get("author_name") else "Unknown author",
            "first_publish_year": book.get("first_publish_year", "Unknown year"),
            "subjects": ", ".join(book.get("subject", [])[:6]) if book.get("subject") else "No subjects found",
            "summary": summary,
            "source": "Open Library"
        }

    except Exception:
        return None
    
def search_books_by_author_online(author: str, limit: int = 5) -> list[dict]:
    try:
        url = "https://openlibrary.org/search.json"
        params = {
            "author": author,
            "limit": limit
        }

        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        docs = data.get("docs", [])
        results = []

        for doc in docs:
            title = doc.get("title")
            if not title:
                continue

            authors = doc.get("author_name", [])
            first_publish_year = doc.get("first_publish_year", "Unknown")

            results.append({
                "title": title,
                "author": ", ".join(authors) if authors else author,
                "year": first_publish_year,
                "source": "Open Library"
            })

        return results

    except Exception as e:
        print(f"Author web fallback error: {e}")
        return []