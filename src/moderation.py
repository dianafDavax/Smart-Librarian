from pathlib import Path

BAD_WORDS_FILE = Path("data/inappropriate_words.txt")


def load_bad_words() -> list[str]:
    if not BAD_WORDS_FILE.exists():
        return []

    with open(BAD_WORDS_FILE, "r", encoding="utf-8") as f:
        return [line.strip().lower() for line in f if line.strip()]


BAD_WORDS = load_bad_words()


def contains_inappropriate_language(text: str) -> bool:
    normalized_text = text.lower()
    return any(word in normalized_text for word in BAD_WORDS)