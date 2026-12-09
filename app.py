import streamlit as st
from pypdf import PdfReader
from google import genai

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
    # put the usual free-tier friendly ones first
    favorites = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash"]
    names.sort()
    first = [n for n in favorites if n in names]
    rest = [n for n in names if n not in first]
    return first + rest or ["gemini-2.5-flash"]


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


def ask(question, sources):
    prompt = f"""You are a study assistant. Answer ONLY using the sources below.
After each claim, cite it like (file name, page N).
If the answer is not in the sources, say you couldn't find it in the sources.

SOURCES:
{sources}

QUESTION: {question}"""
    try:
        return client.models.generate_content(model=MODEL, contents=prompt).text
    except Exception as e:
        # show the real error (Streamlit hides uncaught ones)
        if "429" in str(e):
            return ("⚠️ This model's free quota is used up or not available. "
                    "Pick a different model in the sidebar and try again.")
        return f"⚠️ Gemini error: {e}"


# ---------- Sidebar: sources ----------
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

st.sidebar.success(f"Loaded {len(files)} file(s)")

# ---------- Chat ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("Ask something about your sources..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = ask(question, st.session_state.sources)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
