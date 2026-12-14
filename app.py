import io
import json
import re
import time
import requests
import streamlit as st
from bs4 import BeautifulSoup
from gtts import gTTS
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
    config = types.GenerateContentConfig(
        response_mime_type="application/json" if as_json else "text/plain"
    )
    # try the chosen model first, then the others as backup
    order = [MODEL] + [m for m in MODELS if m != MODEL]
    last_error = ""
    for model in order[:3]:
        for attempt in range(2):  # one retry per model
            try:
                res = client.models.generate_content(
                    model=model, contents=prompt, config=config)
                return res.text, None
            except Exception as e:
                last_error = str(e)
                busy = "503" in last_error or "UNAVAILABLE" in last_error
                if busy and attempt == 0:
                    time.sleep(3)   # wait a bit, then retry same model
                    continue
                break               # quota/other error -> next model
    if "429" in last_error:
        return None, ("The free quota is used up on these models. "
                      "Wait a bit or pick a different model in the sidebar.")
    if "503" in last_error or "UNAVAILABLE" in last_error:
        return None, "Gemini is busy right now. Wait a minute and try again."
    return None, f"Gemini error: {last_error}"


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


def parse_json(text):
    clean = text.replace("```json", "").replace("```", "").strip()
    return json.loads(clean)


def make_quiz(sources, n):
    prompt = f"""Create a {n}-question multiple choice quiz from the sources below.
Return ONLY a JSON list. Each item must look like:
{{"question": "...", "options": ["A text", "B text", "C text", "D text"],
"answer": 0, "explanation": "one short sentence"}}
"answer" is the index (0-3) of the correct option. Use exactly 4 options.
Use only the sources.

SOURCES:
{sources}"""
    text, err = generate(prompt, as_json=True)
    if err:
        return None, err
    try:
        return parse_json(text), None
    except Exception:
        return None, "Couldn't read the quiz the AI made. Try again."


def make_mindmap(sources):
    prompt = f"""Make a mind map of the sources below as a JSON tree.
Format: {{"title": "main topic", "children": [{{"title": "branch", "children": [...]}}]}}
Rules: max 6 main branches, max 4 sub-points per branch, max 3 levels deep,
keep every title under 6 words. Use only the sources.

SOURCES:
{sources}"""
    text, err = generate(prompt, as_json=True)
    if err:
        return None, err
    try:
        return parse_json(text), None
    except Exception:
        return None, "Couldn't read the mind map the AI made. Try again."


def tree_to_dot(tree):
    """Turn the JSON tree into Graphviz DOT text."""
    lines = ["digraph G {", "rankdir=LR;",
             'node [shape=box, style="rounded,filled", fillcolor="#eeeeee", '
             'fontname="Helvetica"];']
    counter = [0]

    def clean(t):
        return str(t).replace('"', "'").replace("\\", "")

    def walk(node, parent=None, depth=0):
        my_id = f"n{counter[0]}"
        counter[0] += 1
        fill = ["#ffd54f", "#90caf9", "#a5d6a7", "#f8bbd0"][min(depth, 3)]
        lines.append(f'{my_id} [label="{clean(node.get("title", ""))}", fillcolor="{fill}"];')
        if parent:
            lines.append(f"{parent} -> {my_id};")
        for child in node.get("children", []) or []:
            walk(child, my_id, depth + 1)

    walk(tree)
    lines.append("}")
    return "\n".join(lines)


def tree_to_outline(node, depth=0):
    out = "  " * depth + "- " + str(node.get("title", "")) + "\n"
    for child in node.get("children", []) or []:
        out += tree_to_outline(child, depth + 1)
    return out


def make_script(sources, turns):
    prompt = f"""Write a friendly podcast conversation between two hosts, Alex and Sam,
explaining the sources below to a student. About {turns} short turns in total,
alternating Alex, Sam, Alex, Sam... Keep each turn 1-3 sentences, casual and clear,
no stage directions or emojis. Start with a quick hello, end with a short wrap-up.
Use only the sources.
Return ONLY a JSON list. Each item: {{"speaker": "Alex", "text": "..."}}

SOURCES:
{sources}"""
    text, err = generate(prompt, as_json=True)
    if err:
        return None, err
    try:
        script = parse_json(text)
        return script[:turns + 4], None
    except Exception:
        return None, "Couldn't read the script the AI made. Try again."


def make_audio(script):
    """Turn the script into one mp3. Alex = US accent, Sam = UK accent."""
    accents = {"Alex": "com", "Sam": "co.uk"}
    buf = io.BytesIO()
    for line in script:
        text = str(line.get("text", "")).strip()
        if not text:
            continue
        tld = accents.get(line.get("speaker", "Alex"), "com")
        gTTS(text=text, lang="en", tld=tld).write_to_fp(buf)
    return buf.getvalue()


def is_youtube(url):
    return "youtube.com" in url or "youtu.be" in url


def read_website(url):
    """Download a web page and return (tagged_text, error)."""
    try:
        r = requests.get(url, timeout=20,
                         headers={"User-Agent": "Mozilla/5.0 (compatible; MyNotebook/1.0)"})
        r.raise_for_status()
    except Exception as e:
        return None, f"Couldn't open {url} ({e})"
    if "html" not in r.headers.get("content-type", "") and "text" not in r.headers.get("content-type", ""):
        return None, f"{url} isn't a normal web page (PDF links: download and upload the file instead)."
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    if len(text) < 200:
        return None, f"Couldn't find readable text on {url} (the site may block bots or need JavaScript)."
    text = text[:60000]
    # split into sections so answers can cite "page N"
    chunks = [text[i:i + 3000] for i in range(0, len(text), 3000)]
    tagged = "\n\n".join(f"[Source: {url} | Page {n}]\n{c}" for n, c in enumerate(chunks, start=1))
    return tagged, None


def read_youtube(url):
    """Let Gemini watch the video and write detailed notes (public videos only)."""
    prompt = ("Watch this video and write detailed, transcript-style notes: everything that is "
              "said and shown, in order, with timestamps like [mm:ss]. No intro or outro text.")
    content = types.Content(parts=[
        types.Part(file_data=types.FileData(file_uri=url)),
        types.Part(text=prompt),
    ])
    text, err = generate(content)
    if err:
        return None, f"Couldn't read the video ({err}). It must be a public video, and very long ones may fail."
    return f"[Source: {url} | Page 1]\n{text}", None


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Sources")
    MODEL = st.selectbox("Model", MODELS)
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)

    st.subheader("Add links")
    st.caption("Websites or YouTube videos, one per line")
    link_box = st.text_area("Links", label_visibility="collapsed",
                            placeholder="https://...", height=100)
    col1, col2 = st.columns(2)
    add_clicked = col1.button("Add links")
    clear_clicked = col2.button("Clear links")

if "links" not in st.session_state:
    st.session_state.links = {}   # url -> tagged text

if clear_clicked:
    st.session_state.links = {}

if add_clicked:
    for url in [u.strip() for u in link_box.splitlines() if u.strip()]:
        if url in st.session_state.links:
            continue
        if not url.startswith("http"):
            st.sidebar.error(f"Not a link: {url}")
            continue
        with st.sidebar:
            with st.spinner(f"Reading {url[:40]}..."):
                if is_youtube(url):
                    text, err = read_youtube(url)
                else:
                    text, err = read_website(url)
        if err:
            st.sidebar.error(err)
        else:
            st.session_state.links[url] = text

if st.session_state.links:
    with st.sidebar.expander(f"{len(st.session_state.links)} link(s) added"):
        for u in st.session_state.links:
            st.write(u)

if not files and not st.session_state.links:
    st.info("Upload a PDF or add a link in the sidebar to get started.")
    st.stop()

# Only rebuild the sources when the files or links change
key = (tuple((f.name, f.size) for f in files), tuple(st.session_state.links))
if st.session_state.get("files_key") != key:
    pdf_text = read_pdfs(files) if files else ""
    link_text = "\n\n".join(st.session_state.links.values())
    st.session_state.sources = (pdf_text + "\n\n" + link_text).strip()
    st.session_state.files_key = key
    st.session_state.messages = []
    st.session_state.summary = None
    st.session_state.cards = None
    st.session_state.quiz = None
    st.session_state.quiz_id = 0
    st.session_state.quiz_done = False
    st.session_state.mindmap = None
    st.session_state.script = None
    st.session_state.audio = None

st.sidebar.success(f"Loaded {len(files)} file(s) and {len(st.session_state.links)} link(s)")

tab_chat, tab_sum, tab_cards, tab_quiz, tab_map, tab_audio = st.tabs(
    ["💬 Chat", "📝 Summary", "🃏 Flashcards", "❓ Quiz", "🧠 Mind map", "🎧 Audio"]
)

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
    n = st.slider("How many cards?", 2, 20, 10)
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

# ---------- Quiz ----------
with tab_quiz:
    qn = st.slider("How many questions?", 2, 15, 5)
    if st.button("Generate quiz"):
        with st.spinner("Writing quiz..."):
            quiz, err = make_quiz(st.session_state.sources, qn)
        if err:
            st.error(err)
        else:
            st.session_state.quiz = quiz
            st.session_state.quiz_id += 1   # fresh radio buttons
            st.session_state.quiz_done = False

    quiz = st.session_state.quiz
    if quiz:
        qid = st.session_state.quiz_id
        for i, q in enumerate(quiz):
            st.markdown(f"**{i + 1}. {q.get('question', '')}**")
            st.radio("Choose one", q.get("options", []), index=None,
                     key=f"q{qid}_{i}", label_visibility="collapsed")
            if st.session_state.quiz_done:
                options = q.get("options", [])
                correct = options[q.get("answer", 0)] if options else ""
                picked = st.session_state.get(f"q{qid}_{i}")
                if picked == correct:
                    st.success(f"Correct! {q.get('explanation', '')}")
                else:
                    st.error(f"Answer: {correct}. {q.get('explanation', '')}")

        if st.button("Check answers"):
            st.session_state.quiz_done = True
            st.rerun()

        if st.session_state.quiz_done:
            score = 0
            for i, q in enumerate(quiz):
                options = q.get("options", [])
                correct = options[q.get("answer", 0)] if options else ""
                if st.session_state.get(f"q{qid}_{i}") == correct:
                    score += 1
            st.subheader(f"Score: {score} / {len(quiz)}")

# ---------- Mind map ----------
with tab_map:
    if st.button("Generate mind map"):
        with st.spinner("Drawing mind map..."):
            tree, err = make_mindmap(st.session_state.sources)
        if err:
            st.error(err)
        else:
            st.session_state.mindmap = tree

    if st.session_state.mindmap:
        try:
            st.graphviz_chart(tree_to_dot(st.session_state.mindmap),
                              use_container_width=True)
        except Exception:
            st.warning("Couldn't draw the diagram, showing the outline instead.")
        with st.expander("Text outline"):
            st.markdown(tree_to_outline(st.session_state.mindmap))

# ---------- Audio overview ----------
with tab_audio:
    st.caption("Two AI hosts talk through your sources like a podcast.")
    turns = st.slider("Length (number of turns)", 4, 12, 8)
    if st.button("Generate audio overview"):
        with st.spinner("Writing the script..."):
            script, err = make_script(st.session_state.sources, turns)
        if err:
            st.error(err)
        else:
            try:
                with st.spinner("Recording the voices..."):
                    audio = make_audio(script)
                st.session_state.script = script
                st.session_state.audio = audio
            except Exception as e:
                st.session_state.script = script
                st.session_state.audio = None
                st.error(f"Couldn't make the audio ({e}). The script is below.")

    if st.session_state.audio:
        st.audio(st.session_state.audio, format="audio/mp3")
        st.download_button("Download audio", st.session_state.audio,
                           file_name="audio_overview.mp3", mime="audio/mp3")
    if st.session_state.script:
        with st.expander("Script"):
            for line in st.session_state.script:
                st.markdown(f"**{line.get('speaker', '')}:** {line.get('text', '')}")

# ---------- Chat input (must stay at the bottom) ----------
if question := st.chat_input("Ask something about your sources..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Thinking..."):
        answer = ask(question, st.session_state.sources)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()
