import json
from openai import OpenAI

from src.config import OPENAI_API_KEY, CHAT_MODEL
from src.repository import get_book_by_exact_title, get_all_book_titles, get_books_by_author
from src.vector_store import search_books
from src.preference_engine import rerank_candidates
from src.tools import get_summary_by_title
from src.web_fallback import search_book_online, search_books_by_author_online

client = OpenAI(api_key=OPENAI_API_KEY)


# -------------------------
# TOOL DEFINITIONS
# -------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_summary_by_title",
            "description": "Return the full summary of a book from the local database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Exact book title from the candidate list"
                    }
                },
                "required": ["title"]
            }
        }
    }
]


# -------------------------
# HELPER: detect recommendation requests
# -------------------------

def is_recommendation_request(user_query: str) -> bool:
    query_lower = user_query.lower().strip()

    recommendation_markers = [
        "recommend",
        "suggest",
        "i want",
        "i would like",
        "give me",
        "find me",
        "looking for",
        "something like",
        "similar to",
        "book with",
        "books with"
    ]

    return any(marker in query_lower for marker in recommendation_markers)

def is_new_recommendation_query(user_query: str) -> bool:
    query_lower = user_query.lower().strip()

    recommendation_markers = [
        "recommend",
        "suggest",
        "another book",
        "another fantasy book",
        "give me another",
        "find me another",
        "one that i did not read",
        "one i did not read",
        "something else",
        "a different book",
        "another one",
        "one more",
        "something else",
        "a different one"
    ]

    return any(marker in query_lower for marker in recommendation_markers)

# -------------------------
# HELPER: detect possible book title
# -------------------------

def looks_like_possible_book_title(text: str) -> bool:
    clean_text = text.strip(" ?\"'").lower()

    if not clean_text:
        return False

    off_topic_markers = [
        "weather",
        "whether",
        "temperature",
        "forecast",
        "currency",
        "exchange",
        "exchange rate",
        "euro",
        "dollar",
        "cost",
        "price",
        "right now",
        "today",
        "tomorrow",
        "president",
        "capital",
        "population",
        "news",
        "stock",
        "bitcoin",
        "football",
        "movie",
        "restaurant",
        "flight",
        "hotel",
        "time",
        "date",
        "country"
    ]

    if any(marker in clean_text for marker in off_topic_markers):
        return False

    # Reject obvious math expressions
    math_symbols = ["+", "-", "*", "/", "="]
    if any(symbol in clean_text for symbol in math_symbols):
        return False

    # Too long → unlikely title
    if len(clean_text.split()) > 8:
        return False

    return True


# -------------------------
# HELPER: detect book-related queries
# -------------------------

def is_book_related_query(user_query: str, memory: dict | None = None) -> bool:
    query_lower = user_query.lower().strip()

    # If there is memory and the query clearly refers to the last discussed book,
    # we treat it as book-related.
    if memory and memory.get("last_book_title"):
        follow_up_markers = [
            "who wrote it",
            "who is the author",
            "author",
            "tell me more",
            "summary",
            "what is it about",
            "more about it",
            "describe",
            "description",
            "does it have",
            "is it",
            "genre",
            "genres",
            "theme",
            "themes",
            "longer",
            "expand",
            "more details",
            "another",
            "another one",
            "something else",
            "a different one",
            "what other books did she write",
            "what other books did he write",
            "what else did she write",
            "what else did he write",
            "other books by this author",
            "other books by her",
            "other books by him",
        ]
        if any(marker in query_lower for marker in follow_up_markers):
            return True

    # "tell me about X" can be a book query even if the title is not local
    if query_lower.startswith("tell me about "):
        possible_title = user_query[len("tell me about "):]
        return looks_like_possible_book_title(possible_title)

    # "what is X" can also be a book query if X looks like a title
    if query_lower.startswith("what is "):
        possible_title = user_query[len("what is "):]
        return looks_like_possible_book_title(possible_title)

    # Exact local title
    all_titles = get_all_book_titles()
    if any(query_lower == title.lower() for title in all_titles):
        return True

    # Standalone short query that looks like a title
    if len(query_lower.split()) <= 6 and looks_like_possible_book_title(user_query):
        return True

    book_keywords = [
        "book",
        "books",
        "author",
        "genre",
        "genres",
        "theme",
        "themes",
        "summary",
        "story",
        "novel",
        "read",
        "reading",
        "recommend",
        "suggest",
        "romance",
        "fantasy",
        "thriller",
        "mystery",
        "drama",
        "crime",
        "psychological",
        "science fiction",
        "sci-fi",
        "young adult",
        "epic fantasy",
        "describe",
        "description",
        "title",
        "plot",
        "books by",
        "other books",
        "write"
    ]

    return any(keyword in query_lower for keyword in book_keywords)


# -------------------------
# HELPER: detect exact title queries
# -------------------------

def extract_possible_title(user_query: str) -> str:
    query = user_query.strip()
    query_lower = query.lower()

    patterns = [
        "tell me about ",
        "what is "
    ]

    for pattern in patterns:
        if query_lower.startswith(pattern):
            possible_title = query[len(pattern):].strip(" ?\"'")
            if looks_like_possible_book_title(possible_title):
                return possible_title
            return ""

    # Exact title match in local DB
    all_titles = get_all_book_titles()
    for title in all_titles:
        if query_lower == title.lower():
            return title

    # Do not treat short follow-up/meta questions as titles
    blocked_short_inputs = [
        "author",
        "summary",
        "tell me more",
        "what about",
        "who wrote it",
        "who is the author",
        "does it have",
        "is it",
        "more about it",
        "what is it about",
        "longer",
        "more",
        "details",
        "expand",
        "genre",
        "genres",
        "theme",
        "themes",
        "describe",
        "description",
        "describe this book",
        "describe it",
        "give me a description",
        "a longer one"
    ]

    if (
        len(query.split()) <= 5
        and not is_recommendation_request(query)
        and not any(blocked in query_lower for blocked in blocked_short_inputs)
        and looks_like_possible_book_title(query)
    ):
        return query

    return ""

# -------------------------
# HELPER: detect author related queries
# -------------------------

def extract_author_from_query(user_query: str) -> str:
    query = user_query.strip()
    query_lower = query.lower()

    patterns = [
        "what other books did ",
        "what books did ",
        "other books by ",
        "books by "
    ]

    if query_lower.startswith("what other books did ") and query_lower.endswith(" write?"):
        return query[len("what other books did "):-len(" write?")].strip()

    if query_lower.startswith("what books did ") and query_lower.endswith(" write?"):
        return query[len("what books did "):-len(" write?")].strip()

    if query_lower.startswith("other books by "):
        return query[len("other books by "):].strip(" ?")

    if query_lower.startswith("books by "):
        return query[len("books by "):].strip(" ?")

    return ""

# -------------------------
# HELPER: follow-up detection
# -------------------------

def is_follow_up_question(user_query: str) -> bool:
    query_lower = user_query.lower().strip()

    follow_up_markers = [
        "what about",
        "who wrote it",
        "who is the author",
        "and the author",
        "does it have",
        "is it similar",
        "tell me more",
        "another one like that",
        "what happens",
        "is it romance",
        "is it fantasy",
        "summary",
        "more about it",
        "what is it about",
        "describe this book",
        "give me a description",
        "describe it",
        "more details",
        "a longer one",
        "description",
        "genre",
        "genres",
        "theme",
        "themes",
        "what other books did she write",
        "what other books did he write",
        "what else did she write",
        "what else did he write",
        "other books by this author",
        "other books by her",
        "other books by him",
    ]

    return any(marker in query_lower for marker in follow_up_markers)


# -------------------------
# HELPER: build history text
# -------------------------

def build_chat_history_text(history: list[dict] | None, max_messages: int = 6) -> str:
    if not history:
        return "No previous conversation."

    recent_messages = history[-max_messages:]
    lines = []

    for msg in recent_messages:
        role = msg.get("role", "user").upper()
        content = msg.get("content", "")
        lines.append(f"{role}: {content}")

    return "\n".join(lines)


# -------------------------
# HELPER: build memory text
# -------------------------

def build_memory_text(memory: dict | None) -> str:
    if not memory:
        return "No saved memory."

    return (
        f"Last book title: {memory.get('last_book_title')}\n"
        f"Last book author: {memory.get('last_book_author')}\n"
        f"Last source: {memory.get('last_source')}\n"
        f"Last user intent: {memory.get('last_user_intent')}"
    )


# -------------------------
# HELPER: direct follow-up handling
# -------------------------

def handle_follow_up_question(user_query: str, memory: dict | None = None) -> str | None:
    if not memory or not memory.get("last_book_title"):
        return None

    query_lower = user_query.lower().strip()
    last_title = memory.get("last_book_title")
    last_author = memory.get("last_book_author")
    last_source = memory.get("last_source")

    local_book = get_book_by_exact_title(last_title)

    # AUTHOR
    if any(x in query_lower for x in ["who wrote it", "who is the author", "author"]):
        if last_author:
            return f"The author of **{last_title}** is **{last_author}**."
        return f"I remember the last book was **{last_title}**, but I do not have the author saved."

    # OTHER BOOKS BY SAME AUTHOR
    if any(x in query_lower for x in [
        "what other books did she write",
        "what other books did he write",
        "what else did she write",
        "what else did he write",
        "other books by this author",
        "other books by her",
        "other books by him"
    ]):
        if not last_author:
            return f"I remember the last book was **{last_title}**, but I do not have the author saved."

        author_books = get_books_by_author(last_author)
        other_titles = [
            book["title"]
            for book in author_books
            if book.get("title", "").strip().lower() != last_title.strip().lower()
        ]

        if other_titles:
            return f"**{last_author}** also wrote: **{', '.join(other_titles)}**."

        return (
            f"The author of **{last_title}** is **{last_author}**, "
            f"but I do not have other books by this author in my local database."
        )

    # SUMMARY / DESCRIPTION
    if any(x in query_lower for x in [
        "tell me more",
        "summary",
        "what is it about",
        "more about it",
        "longer",
        "longer one",
        "more details",
        "expand",
        "a longer one",
        "describe",
        "describe this book",
        "describe it",
        "give me a description",
        "description"
    ]):
        if local_book:
            summary = get_summary_by_title(last_title)
            return f"Here is more about **{last_title}**:\n\n{summary}"

        if last_source == "web":
            return (
                f"I remember the last book was **{last_title}**, and it came from the online fallback. "
                f"I can tell you the information I already found, but I do not have a longer local summary for it."
            )

        return f"I remember the last book was **{last_title}**, but I could not find a local summary for it."

    # GENRES
    if "genre" in query_lower or "genres" in query_lower:
        if local_book:
            genres = local_book.get("genres", [])
            if genres:
                return f"The genres of **{last_title}** are: **{', '.join(genres)}**."
            return f"I found **{last_title}**, but I do not have genre information for it."

        if last_source == "web":
            return (
                f"I remember the last book was **{last_title}**, but it came from the online fallback, "
                f"so I do not have structured local genre information for it."
            )

        return f"I remember the last book was **{last_title}**, but I could not find its local details."

    # THEMES
    if "theme" in query_lower or "themes" in query_lower:
        if local_book:
            themes = local_book.get("themes", [])
            if themes:
                return f"The main themes of **{last_title}** are: **{', '.join(themes)}**."
            return f"I found **{last_title}**, but I do not have theme information for it."

        if last_source == "web":
            return (
                f"I remember the last book was **{last_title}**, but it came from the online fallback, "
                f"so I do not have structured local theme information for it."
            )

        return f"I remember the last book was **{last_title}**, but I could not find its local details."

    # GENERAL GENRE CHECK
    if local_book:
        genres = [g.lower() for g in local_book.get("genres", [])]

        common_genres = [
            "fantasy",
            "romance",
            "thriller",
            "mystery",
            "drama",
            "crime",
            "psychological",
            "young adult",
            "epic fantasy",
            "science fiction"
        ]

        for genre in common_genres:
            if genre in query_lower:
                if genre in genres:
                    return f"Yes, **{last_title}** includes {genre}."
                return f"No, **{last_title}** is not mainly a {genre} book."

    return None


# -------------------------
# FLOW 1: specific book question
# -------------------------

def handle_specific_book(user_query: str, memory: dict | None = None) -> str | None:
    title = extract_possible_title(user_query)

    if not title:
        return None

    # Check local database
    local_book = get_book_by_exact_title(title)
    if local_book:
        if memory is not None:
            memory["last_book_title"] = local_book["title"]
            memory["last_book_author"] = local_book["author"]
            memory["last_source"] = "local"
            memory["last_user_intent"] = "specific_book"

        return (
            f"**{local_book['title']}**\n\n"
            f"**Author:** {local_book['author']}\n\n"
            f"**Genres:** {', '.join(local_book.get('genres', []))}\n\n"
            f"**Themes:** {', '.join(local_book.get('themes', []))}\n\n"
            f"**Summary:**\n{local_book['summary']}"
        )

    # Fallback to web search
    web_book = search_book_online(title)
    if web_book:
        if memory is not None:
            memory["last_book_title"] = web_book["title"]
            memory["last_book_author"] = web_book["author"]
            memory["last_source"] = "web"
            memory["last_user_intent"] = "specific_book"

        return (
            f"This book is not in the local database, but I found it online.\n\n"
            f"**Title:** {web_book['title']}\n\n"
            f"**Author:** {web_book['author']}\n\n"
            f"**Year:** {web_book['first_publish_year']}\n\n"
            f"**Topics:** {web_book['subjects']}\n\n"
            f"**Summary:**\n{web_book['summary']}\n\n"
            f"**Source:** {web_book['source']}"
        )

    return "I could not find this book either locally or online."


def handle_author_books_query(user_query: str, memory: dict | None = None) -> str | None:
    query_lower = user_query.lower().strip()

    explicit_author_markers = [
        "what other books did ",
        "what books did ",
        "other books by ",
        "books by "
    ]

    follow_up_author_markers = [
        "what other books did she write",
        "what other books did he write",
        "what other books did she wrote",
        "what other books did he wrote",
        "what else did she write",
        "what else did he write",
        "other books by this author",
        "other books by her",
        "other books by him"
    ]

    author_name = ""

    # direct author query
    if any(query_lower.startswith(marker) for marker in explicit_author_markers):
        author_name = extract_author_from_query(user_query)

    # follow-up based on memory
    elif any(marker in query_lower for marker in follow_up_author_markers):
        if memory and memory.get("last_book_author"):
            author_name = memory["last_book_author"]

    if not author_name:
        return None

    # 1. local DB first
    local_books = get_books_by_author(author_name)

    if local_books:
        titles = []
        last_title = memory.get("last_book_title") if memory else None

        for book in local_books:
            title = book.get("title", "").strip()
            if not title:
                continue
            if last_title and title.lower() == last_title.strip().lower():
                continue
            titles.append(title)

        if titles:
            return f"Books by **{author_name}** in my local database: **{', '.join(titles)}**."

        return (
            f"I found **{author_name}** in my local database, "
            f"but I do not have other titles besides **{memory.get('last_book_title', 'the current one')}**."
        )

    # 2. web fallback
    web_books = search_books_by_author_online(author_name)

    if web_books:
        titles = [book["title"] for book in web_books if book.get("title")]
        if titles:
            return (
                f"I did not find books by **{author_name}** in my local database, "
                f"but I found these online: **{', '.join(titles)}**.\n\n"
                f"**Source:** Open Library"
            )

    return f"I could not find books by **{author_name}** locally or online."
# -------------------------
# FLOW 2: recommendation
# -------------------------

def recommend_book(
    user_query: str,
    history: list[dict] | None = None,
    memory: dict | None = None
) -> str:
     # 1. Reject off-topic questions
    if not is_book_related_query(user_query, memory):
        return (
            "I can only help with books and book recommendations. "
            "Please ask me about a book title, a genre, an author, or ask for a recommendation."
        )

    # 2. Handle author book queries
    author_books_answer = handle_author_books_query(user_query, memory)
    if author_books_answer:
        return author_books_answer
    
    # 3. If the user is clearly asking for a new recommendation,
    # do NOT treat it as a follow-up about the previous book.
    if not is_new_recommendation_query(user_query):
        follow_up_answer = handle_follow_up_question(user_query, memory)
        if follow_up_answer:
            return follow_up_answer

    # 4. Handle specific title questions
    direct = handle_specific_book(user_query, memory)
    if direct:
        return direct

    # 5. RAG → retrieve candidates
    results = search_books(user_query, n_results=5)

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    candidates = []
    for doc, meta in zip(docs, metas):
        candidates.append({
            "title": meta.get("title"),
            "author": meta.get("author"),
            "genres": meta.get("genres", "").split(", "),
            "themes": meta.get("themes", "").split(", "),
            "document": doc
        })

    if not candidates:
        return "I couldn't find relevant books."

    # 5. Personalization
    candidates = rerank_candidates(candidates)

    # Keep top 3
    top_candidates = candidates[:3]

    candidates_text = "\n\n".join(
        [
            f"Title: {c['title']}\n"
            f"Author: {c['author']}\n"
            f"Genres: {c['genres']}\n"
            f"Themes: {c['themes']}\n"
            for c in top_candidates
        ]
    )

    history_text = build_chat_history_text(history)
    memory_text = build_memory_text(memory)

    follow_up_hint = ""
    if is_follow_up_question(user_query) and memory and memory.get("last_book_title"):
        follow_up_hint = (
            f"\nThis follow-up question is most likely about this book: "
            f"{memory['last_book_title']}."
        )

    # 6. GPT decision
    system_prompt = """
You are a smart book recommendation assistant.

Rules:
1. If the user asks for a recommendation, recommend ONE book from the candidate list.
2. Explain clearly why it matches the user's request.
3. Mention user preferences if relevant.
4. If the user asks a follow-up question, use the conversation history and saved memory.
5. You MUST call get_summary_by_title using the exact title from the candidate list.
6. If the user asks about anything unrelated to books, do not answer that topic and say you only handle books.
7. Answer in English.
"""

    user_prompt = f"""
Current user request:
{user_query}

Conversation history:
{history_text}

Saved memory:
{memory_text}
{follow_up_hint}

Candidate books:
{candidates_text}
"""

    first_response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "get_summary_by_title"}}
    )

    message = first_response.choices[0].message

    if message.tool_calls:
        tool_messages = []

        for tool_call in message.tool_calls:
            if tool_call.function.name == "get_summary_by_title":
                args = json.loads(tool_call.function.arguments)
                selected_title = args["title"]
                summary = get_summary_by_title(selected_title)
                selected_book = get_book_by_exact_title(selected_title)

                if memory is not None:
                    memory["last_book_title"] = selected_title
                    memory["last_book_author"] = selected_book["author"] if selected_book else None
                    memory["last_source"] = "local"
                    memory["last_user_intent"] = "recommendation"

                tool_messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": summary
                })

        second_response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": message.tool_calls
                },
                *tool_messages
            ]
        )

        return second_response.choices[0].message.content

    # Fallback safety: save first candidate if tool calling somehow fails
    if memory is not None and top_candidates:
        memory["last_book_title"] = top_candidates[0]["title"]
        memory["last_book_author"] = top_candidates[0]["author"]
        memory["last_source"] = "local"
        memory["last_user_intent"] = "recommendation"

    return message.content or "I couldn't generate the recommendation."