import json
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types

st.set_page_config(page_title="My Notebook", page_icon="📓", layout="wide")
st.title("📓 My Notebook")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


@st.cache_resource
def get_models():
    """Ask Gemini which models this key can use (Flash ones only)."""
    skip = ("image", "tts", "live", "audio", "embedding", "robotics", "omni", "preview")
    names = []
    for m in client.models.list():
        actions = m.supported_actions or []
        name = m.name.replace("models/", "")
        if "generateContent" in actions and "flash" in name:
            if not any(s in name for s in skip):
                names.append(name)
    favorites = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash"]
    names.sort()
    first = [n for n in favorites if n in names]
    rest = [n for n in names if n not in first]
    return first + rest or ["gemini-3.5-flash-lite"]


MODELS = get_models()


def read_pdfs(files):
    """Return one big string with [Source: file | Page N] tags."""
    chunks = []
    for f in files:
        reader = PdfReader(f)
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                chunks.append(f"[Source: {f.name} | Page {i}]\n{text}")
    return "\n\n".join(chunks)


def generate(prompt, as_json=False):
    """Call Gemini. Returns (text, error)."""
    try:
        config = types.GenerateContentConfig(
            response_mime_type="application/json" if as_json else "text/plain"
        )
        res = client.models.generate_content(model=MODEL, contents=prompt, config=config)
        return res.text, None
    except Exception as e:
        if "429" in str(e):
            return None, ("This model's free quota is used up or not available. "
                          "Pick a different model in the sidebar and try again.")
        return None, f"Gemini error: {e}"


def ask(question, sources):
    prompt = f"""You are a study assistant. Answer ONLY using the sources below.
After each claim, cite it like (file name, page N).
If the answer is not in the sources, say you couldn't find it in the sources.

SOURCES:
{sources}

QUESTION: {question}"""
    text, err = generate(prompt)
    return text if text else f"⚠️ {err}"


def make_summary(sources):
    prompt = f"""Write a clear study summary of the sources below.
Format: a 2-3 sentence overview, then 'Key points' as bullets,
then 'Important terms' as short definitions.
Cite pages like (page N). Use only the sources.

SOURCES:
{sources}"""
    return generate(prompt)


def make_flashcards(sources, n):
    prompt = f"""Create {n} flashcards from the sources below for studying.
Return ONLY a JSON list. Each item: {{"front": "question", "back": "short answer"}}.
Cover the most important concepts. Use only the sources.

SOURCES:
{sources}"""
    text, err = generate(prompt, as_json=True)
    if err:
        return None, err
    try:
        clean = text.replace("```json", "").replace("```", "").strip()
        cards = json.loads(clean)
        return cards, None
    except Exception:
        return None, "Couldn't read the flashcards the AI made. Try again."


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Sources")
    MODEL = st.selectbox("Model", MODELS)
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

if not files:
    st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

# Only re-read PDFs when the uploaded files change
key = tuple((f.name, f.size) for f in files)
if st.session_state.get("files_key") != key:
    st.session_state.sources = read_pdfs(files)
    st.session_state.files_key = key
    st.session_state.messages = []
    st.session_state.summary = None
    st.session_state.cards = None

st.sidebar.success(f"Loaded {len(files)} file(s)")

tab_chat, tab_sum, tab_cards = st.tabs(["💬 Chat", "📝 Summary", "🃏 Flashcards"])

# ---------- Chat ----------
with tab_chat:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

# ---------- Summary ----------
with tab_sum:
    if st.button("Generate summary"):
        with st.spinner("Writing summary..."):
            text, err = make_summary(st.session_state.sources)
        if err:
            st.error(err)
        else:
            st.session_state.summary = text
    if st.session_state.summary:
        st.markdown(st.session_state.summary)
        st.download_button("Download summary", st.session_state.summary,
                           file_name="summary.txt")

# ---------- Flashcards ----------
with tab_cards:
    n = st.slider("How many cards?", 5, 20, 10)
    if st.button("Generate flashcards"):
        with st.spinner("Making flashcards..."):
            cards, err = make_flashcards(st.session_state.sources, n)
        if err:
            st.error(err)
        else:
            st.session_state.cards = cards
    if st.session_state.cards:
        st.caption("Tap a card to reveal the answer")
        for i, c in enumerate(st.session_state.cards, start=1):
            with st.expander(f"{i}. {c.get('front', '')}"):
                st.write(c.get("back", ""))

# ---------- Chat input (must stay at the bottom) ----------
if question := st.chat_input("Ask something about your sources..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Thinking..."):
        answer = ask(question, st.session_state.sources)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()
