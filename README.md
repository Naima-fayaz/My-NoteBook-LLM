# 📓 My Notebook

A NotebookLM-style study app. Upload your PDFs and turn them into answers, summaries, flashcards, quizzes, mind maps and a podcast-style audio overview, all based only on your own sources.

Built with **Streamlit** and the **Gemini API**.

## Features

| Tab | What it does |
| --- | --- |
| 💬 Chat | Ask questions. Answers come only from your PDFs, with file and page citations. |
| 📝 Summary | Overview, key points and important terms. Downloadable as text. |
| 🃏 Flashcards | 2 to 20 cards. Tap a card to reveal the answer. |
| ❓ Quiz | 2 to 15 multiple-choice questions with a score and explanations. |
| 🧠 Mind map | A color-coded diagram of the main topics, plus a text outline. |
| 🎧 Audio | Two AI hosts discuss your sources. Play it or download the mp3. |

## How it works

1. PDFs are read page by page with `pypdf`, and each page is tagged with its file name and page number.
2. The text is sent to Gemini with a different prompt for each feature.
3. For flashcards, quizzes and mind maps, Gemini returns JSON that the app turns into interactive elements (the mind map is drawn with Graphviz).
4. For the audio overview, Gemini writes a two-host script and `gTTS` turns it into speech.
5. The app lists the models your API key can use, lets you choose one in the sidebar, and automatically retries or switches model if one is busy or out of quota.

## Run it locally

```bash
git clone https://github.com/Naima-fayaz/My-NoteBook-LLM.git
cd My-NoteBook-LLM
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your-key-here"
```

Then start the app:

```bash
streamlit run app.py
```

Get a free API key from [Google AI Studio](https://aistudio.google.com/). Never commit your key to GitHub.

## Deploy on Streamlit Cloud

1. Push this repo to GitHub.
2. Create a new app on [Streamlit Cloud](https://streamlit.io/cloud) and point it to `app.py`.
3. In **Advanced settings → Secrets**, add `GEMINI_API_KEY = "your-key-here"`.

## Screenshots

_Add screenshots of each tab here._

## Limitations

- Works best with text-based PDFs. Scanned PDFs without selectable text won't work.
- Very large PDFs may hit the free-tier token limits.
- The audio voices come from the free `gTTS` service, so they sound robotic.
- Free-tier Gemini limits apply, so you may sometimes need to wait or switch model.

## Possible next steps

- Support for URLs, YouTube links and pasted text as sources
- Saving notebooks between sessions
- More natural voices for the audio overview
