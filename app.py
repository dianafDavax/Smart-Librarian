import os
import streamlit as st

from src.audio_service import transcribe_audio_file
from src.moderation import contains_inappropriate_language
from src.repository import add_read_book
from src.recommender import recommend_book
from src.ui_helpers import format_read_books_for_ui

# -------------------------
# PAGE CONFIG
# -------------------------

st.set_page_config(
    page_title="Smart Librarian",
    layout="wide"
)


# -------------------------
# HELPERS
# -------------------------

def reset_memory() -> dict:
    return {
        "last_book_title": None,
        "last_book_author": None,
        "last_source": None,
        "last_user_intent": None
    }


def process_prompt(prompt: str) -> None:
    is_blocked = contains_inappropriate_language(prompt)

    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "is_blocked": is_blocked
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    if is_blocked:
        print(f"Blocked locally before sending to LLM: {prompt}")

        answer = (
            "Please use appropriate language. "
            "I can help you with book recommendations if you rephrase your request."
        )

        with st.chat_message("assistant"):
            st.warning(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "is_blocked": True
        })
        return

    with st.chat_message("assistant"):
        with st.spinner("Searching for the best recommendation..."):
            print(f"Sending prompt to recommender: {prompt}")
            answer = recommend_book(
                prompt,
                st.session_state.messages,
                st.session_state.memory
            )
            st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "is_blocked": False
    })


# -------------------------
# SESSION STATE
# -------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = ""

if "memory" not in st.session_state:
    st.session_state.memory = reset_memory()

if "last_transcript" not in st.session_state:
    st.session_state.last_transcript = ""

if "audio_input_key" not in st.session_state:
    st.session_state.audio_input_key = 0

TEMP_AUDIO_DIR = "temp_audio"
os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)

# -------------------------
# HEADER
# -------------------------

st.title("Smart Librarian")
st.caption("Discover books based on your taste, reading history, and specific titles.")

with st.container():
    col1, col2 = st.columns([2, 1])

    with col1:
        st.info(
            "Ask for recommendations by genre, theme, mood, or similar books. "
            "You can also ask about a specific title."
        )

    with col2:
        st.success("Voice input is enabled.")

st.divider()

# -------------------------
# TABS
# -------------------------

tab_chat, tab_read = st.tabs(["Recommendations", "My Library"])

# =========================
# TAB 1 — CHAT
# =========================

with tab_chat:
    left_col, right_col = st.columns([2, 1])

    with left_col:
        st.subheader("Chat with your AI librarian")

        # Quick suggestion prompts
        st.markdown("**Quick ideas**")
        s1, s2, s3 = st.columns(3)

        with s1:
            if st.button("Fantasy", use_container_width=True):
                st.session_state.pending_prompt = "Recommend me a fantasy book"

        with s2:
            if st.button("Thriller", use_container_width=True):
                st.session_state.pending_prompt = "Recommend me a thriller"

        with s3:
            if st.button("Something like Game of Thrones", use_container_width=True):
                st.session_state.pending_prompt = "Recommend me something like A Game of Thrones"

        st.write("")

        # Voice input
        st.markdown("**Voice input**")
        audio_value = st.audio_input("Record a question", key=f"audio_input_{st.session_state.audio_input_key}")

        if audio_value is not None:
            temp_audio_path = os.path.join(TEMP_AUDIO_DIR, "input.wav")

            try:
                with open(temp_audio_path, "wb") as f:
                    f.write(audio_value.getvalue())

                transcribed_text = transcribe_audio_file(temp_audio_path)

                if transcribed_text and transcribed_text.strip():
                    st.session_state.last_transcript = transcribed_text.strip()
                    st.session_state.pending_prompt = st.session_state.last_transcript
                else:
                    st.warning("I couldn't understand the audio. Please try again.")

            except Exception as e:
                st.error(f"Audio transcription failed: {e}")

            finally:
                if os.path.exists(temp_audio_path):
                    os.remove(temp_audio_path)

        if st.session_state.last_transcript:
            st.success(f"Transcription: {st.session_state.last_transcript}")

        # Chat history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        typed_prompt = st.chat_input("Ask for a recommendation or ask about a specific book...")

        prompt = None

        # Priority: typed input first
        if typed_prompt and typed_prompt.strip():
            prompt = typed_prompt.strip()
        elif st.session_state.pending_prompt:
            prompt = st.session_state.pending_prompt.strip()

        # Clear pending prompt only after it is actually used
        if prompt:
            st.session_state.pending_prompt = ""
            process_prompt(prompt)

    with right_col:
        st.subheader("How to use")
        st.markdown(
            """
            - Ask for a genre or mood  
            - Ask about a specific title  
            - Use voice input  
            - Add books in **My Library** for personalized recommendations  
            """
        )

        st.subheader("Examples")
        st.markdown(
            """
            - Recommend me a fantasy book with romance  
            - I want a mystery with plot twists  
            - Tell me about Fourth Wing  
            - Recommend something similar to what I read  
            """
        )

        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pending_prompt = ""
            st.session_state.memory = reset_memory()
            st.session_state.last_transcript = ""
            st.session_state.audio_input_key += 1

            for file in os.listdir(TEMP_AUDIO_DIR):
                file_path = os.path.join(TEMP_AUDIO_DIR, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)

            st.rerun()

        # -------------------------
        # DEBUG PANEL
        # -------------------------

        with st.expander("Debug panel"):
            st.markdown("**Current memory**")
            st.json(st.session_state.memory)

            st.markdown("**Pending prompt**")
            st.write(st.session_state.pending_prompt if st.session_state.pending_prompt else "None")

            st.markdown("**Message count**")
            st.write(len(st.session_state.messages))

            st.markdown("**Recent messages**")
            recent_messages = st.session_state.messages[-4:] if st.session_state.messages else []

            if recent_messages:
                for i, msg in enumerate(recent_messages, start=1):
                    role = msg.get("role", "unknown")
                    content = msg.get("content", "")
                    is_blocked = msg.get("is_blocked", False)

                    st.markdown(f"**Message {i} · {role}**")

                    if is_blocked:
                        st.error(content)
                    elif role == "user":
                        st.info(content)
                    else:
                        st.success(content)

                    st.divider()
            else:
                st.write("No messages yet.")

# =========================
# TAB 2 — READ BOOKS
# =========================

with tab_read:
    left_col, right_col = st.columns([2, 1])

    with left_col:
        st.subheader("Add a book you have already read")

        with st.form("read_book_form", clear_on_submit=True):
            title = st.text_input("Title")
            author = st.text_input("Author")
            rating = st.slider("Rating", 1, 5, 4)
            genres = st.text_input("Genres (comma-separated)")
            themes = st.text_input("Themes (comma-separated)")
            liked = st.checkbox("I liked this book")
            notes = st.text_area("Personal notes")

            submitted = st.form_submit_button("Add Book", use_container_width=True)

            if submitted and title and author:
                add_read_book({
                    "title": title,
                    "author": author,
                    "rating": rating,
                    "genres": [g.strip() for g in genres.split(",") if g.strip()],
                    "themes": [t.strip() for t in themes.split(",") if t.strip()],
                    "liked": liked,
                    "notes": notes
                })

                st.success("Book added successfully!")

        st.write("")
        st.subheader("Your reading history")
        st.markdown(format_read_books_for_ui())

    with right_col:
        st.subheader("Help the app understand your taste")
        st.markdown(
            """
            The more you add, the more accurate your recommendations become.

            The app gradually learns:
            - what kinds of books you enjoy
            - which themes you come back to most
            - what you didn’t really like

            This helps it recommend books that feel more personal and more relevant.
            """
        )

        st.subheader("A few tips")
        st.markdown(
            """
            To get better recommendations:

            - add books you enjoyed  
            - be honest with your ratings  
            - use clear genres  
            - include themes that stood out to you  
            """
        )