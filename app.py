import streamlit as st
from pypdf import PdfReader
from google import genai

MODEL = "gemini-flash-latest"

st.set_page_config(page_title="My Notebook", page_icon="📓", layout="wide")
st.title("📓 My Notebook")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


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
        return f"⚠️ Gemini error: {e}"


# ---------- Sidebar: sources ----------
with st.sidebar:
    st.header("Sources")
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
