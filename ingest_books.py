from src.repository import load_books
from src.vector_store import get_collection, embed_text


def build_document(book: dict) -> str:
    genres = ", ".join(book.get("genres", []))
    themes = ", ".join(book.get("themes", []))

    return (
        f"Title: {book['title']}\n"
        f"Author: {book['author']}\n"
        f"Genres: {genres}\n"
        f"Themes: {themes}\n"
        f"Summary: {book['summary']}"
    )


def main():
    books = load_books()
    collection = get_collection()

    existing = collection.get()
    existing_ids = existing.get("ids", [])

    if existing_ids:
        collection.delete(ids=existing_ids)

    ids = []
    documents = []
    metadatas = []
    embeddings = []

    for idx, book in enumerate(books):
        doc = build_document(book)

        ids.append(f"book_{idx}")
        documents.append(doc)
        metadatas.append(
            {
                "title": book["title"],
                "author": book["author"],
                "genres": ", ".join(book.get("genres", [])),
                "themes": ", ".join(book.get("themes", []))
            }
        )
        embeddings.append(embed_text(doc))

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    print("Ingestion completed successfully.")


if __name__ == "__main__":
    main()