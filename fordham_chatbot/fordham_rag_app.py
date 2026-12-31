print(">>> SCRIPT LOADING: Starting imports...")
import streamlit as st
import pandas as pd
import os
import pathlib
import numpy as np
# from sentence_transformers import SentenceTransformer (Unused, removed to speed up build)
import openai
from dotenv import load_dotenv
import pickle
import gc
import json
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo
from agent import run_agent
from agent_tools import Toolbox
from rag_search import CurrentIndex, dedupe_corpus
from usage_limits import MAX_QUESTION_CHARS, UsageLimiter



load_dotenv()

APP_DIR = pathlib.Path(__file__).parent
LOGO = APP_DIR / "data" / "fordham_logo.svg"
MODEL = "gpt-4o-mini"

STARTERS = [
    "How much does the MS in Business Analytics cost in total?",
    "When is the last MSBA deadline if I apply from India?",
    "How much is law school tuition?",
    "How do I get on-campus housing?",
]

st.set_page_config(page_title="RamBot: ask about Fordham", page_icon=str(LOGO), layout="centered")
st.markdown(f"<style>{(APP_DIR / 'styles.css').read_text()}</style>", unsafe_allow_html=True)
print(">>> APP START: Page config set")

if "messages" not in st.session_state:
    st.session_state.messages = []

def one_line(path):
    """Markdown would read an indented line of SVG as a code block."""
    return " ".join(path.read_text().split())


TOPBAR = f'<div class="topbar">{one_line(LOGO)}<b>RamBot</b></div>'

# A full welcome on an empty chat, and a slim bar once it has started
page_top = st.empty()
if st.session_state.messages or st.session_state.get("starter"):
    page_top.markdown(TOPBAR, unsafe_allow_html=True)
    if st.button("New chat", key="new_chat"):
        st.session_state.messages = []
        st.rerun()
else:
    page_top.markdown(
        f"""<div class="hero">{one_line(APP_DIR / 'hero.svg')}<div class="hero-text">
<h1>Ask RamBot about Fordham</h1>
<p>Tuition, deadlines, housing and campus life, answered from Fordham's own web pages with links to check.</p>
</div></div>""".replace("\n", ""),
        unsafe_allow_html=True,
    )

# --- 1. Data Loading & Preparation ---
@st.cache_resource
def load_data():
    # Paths (Relative to this script)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    corpus_path = os.path.join(data_dir, 'corpus.pkl')
    embeddings_path = os.path.join(data_dir, 'embeddings.npy')
    bm25_path = os.path.join(data_dir, 'bm25_index.pkl')
    
    # Download from Hugging Face via standard HTTPS if files are missing
    import urllib.request
    
    REPO_ID = "yeshprabhu03/fordham-rag-data"
    
    files_to_download = ['corpus.pkl', 'embeddings.npy', 'bm25_index.pkl']
    for file_name in files_to_download:
        file_path = os.path.join(data_dir, file_name)
        if not os.path.exists(file_path):
            try:
                url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/{file_name}"
                print(f">>> DOWNLOADING: {file_name} from URL: {url}...")
                urllib.request.urlretrieve(url, file_path)
            except Exception as e:
                st.error(f"Failed to download {file_name} via urllib: {e}")
                st.stop()
                return None, None, None

    if os.path.exists(corpus_path) and os.path.exists(embeddings_path):
        print(f">>> DATA LOADING: Found files. Starting read...")
        with st.spinner("Loading data..."):
            df = pd.read_pickle(corpus_path)
            print(f">>> DATA LOADING: Corpus loaded ({len(df)} rows)")
            embeddings = np.load(embeddings_path, mmap_mode="r")
            print(f">>> DATA LOADING: Embeddings loaded ({embeddings.shape})")
            
            # Load BM25
            bm25 = None
            if os.path.exists(bm25_path):
                with open(bm25_path, 'rb') as f:
                    bm25 = pickle.load(f)
                print(">>> DATA LOADING: BM25 index loaded")
            else:
                print(">>> WARNING: BM25 index not found. Hybrid search disabled.")
                
            # The scrape holds many repeated passages; keep one of each.
            try:
                df, embeddings, bm25 = dedupe_corpus(df, embeddings, bm25)
            except ValueError as e:
                st.error(f"Data mismatch! {e} Please regenerate data.")
                st.stop()
            print(f">>> DATA LOADING: {len(df)} unique passages kept")

            return df, embeddings, bm25
    else:
        st.error(f"Data files not found at {corpus_path}! Please run `prepare_data.py` locally to generate data.")
        st.stop()
        return None, None, None


@st.cache_resource
def load_agentforce_current_data():
    """Load the public 2026-27 knowledge snapshot shared with Agentforce."""
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agentforce_current_data.json")
    try:
        with open(data_path, "r", encoding="utf-8") as f:
            bundle = json.load(f)
    except Exception as e:
        st.warning(f"Current admissions data could not be loaded: {e}")
        return CurrentIndex([])
    return CurrentIndex(bundle.get("documents", []))

# Load Data
df_chunks, embeddings_array, bm25_index = load_data()
current_index = load_agentforce_current_data()
# Force GC to clear any temp artifacts from loading
gc.collect()
print(">>> DATA LOADING: Complete, GC run.")

def show(text):
    """Escape dollar signs, which Streamlit would otherwise render as math."""
    return text.replace("$", "\\$")


@st.cache_resource
def usage_limiter():
    """One counter shared by every visitor."""
    return UsageLimiter()


def show_sources(sources):
    if sources:
        with st.expander("View sources"):
            for source in sources:
                st.markdown(f"**[{source['kind']}: {source['title']}]({source['url']})**")
                st.caption(show(source["excerpt"]) + "...")


def message_box(role):
    return st.chat_message(role, avatar=str(LOGO) if role == "assistant" else None)


if "visitor" not in st.session_state:
    st.session_state.visitor = uuid.uuid4().hex  # random, and gone when the page is closed

# Display Chat History
for message in st.session_state.messages:
    with message_box(message["role"]):
        st.markdown(show(message["content"]))
        show_sources(message.get("sources"))

prompt = st.chat_input("Ask a question about Fordham...", max_chars=MAX_QUESTION_CHARS)
if prompt and not st.session_state.messages:
    # Start again so the page opens with the slim bar and its "New chat" button
    st.session_state.starter = prompt
    st.rerun()
prompt = prompt or st.session_state.pop("starter", None)

if not prompt and not st.session_state.messages:
    st.markdown('<p class="starters">Try one of these</p>', unsafe_allow_html=True)
    columns = st.columns(2)
    for i, question in enumerate(STARTERS):
        if columns[i % 2].button(question, key=f"starter_{i}"):
            st.session_state.starter = question
            st.rerun()
    st.markdown(
        '<p class="notice">RamBot is a student project, not an official Fordham service. '
        "Confirm prices and dates with Fordham before you rely on them.</p>",
        unsafe_allow_html=True,
    )

if prompt:
    # Check API Key
    if not os.environ.get("OPENAI_API_KEY"):
         st.error("OpenAI API Key not found! Please check your .env file.")
         st.stop()
         
    today = datetime.now(ZoneInfo("America/New_York")).date()
    allowed, limit_message = usage_limiter().take(st.session_state.visitor, today)
    if not allowed:
        st.warning(limit_message)
        st.stop()
    prompt = prompt[:MAX_QUESTION_CHARS]  # the chat box enforces this too, but only in the browser

    # Display user message
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with message_box("user"):
        st.markdown(show(prompt))

    # Generate Response
    with message_box("assistant"):
        status = st.status("Working on it...")
        message_placeholder = st.empty()
        full_response = ""

        try:
            client = openai.OpenAI()

            def embed(text):
                response = client.embeddings.create(input=text, model="text-embedding-3-small")
                return response.data[0].embedding

            toolbox = Toolbox(
                current_index, df_chunks, embeddings_array, bm25_index,
                embed=embed,
                today=today,
            )

            # The model picks its own tools; show each step, then stream the answer
            steps = 0
            for kind, value in run_agent(client, MODEL, toolbox, history, prompt):
                if kind in ("step", "check"):
                    steps += kind == "step"
                    full_response = ""
                    message_placeholder.empty()
                    status.write(show(value))
                elif kind == "answer":
                    full_response = value
                else:
                    full_response += value
                    message_placeholder.markdown(show(full_response) + "▌")
            message_placeholder.markdown(show(full_response))
            label = f"Used {steps} lookup{'s' if steps != 1 else ''}" if steps else "Answered without a lookup"
            status.update(label=label, state="complete")

            show_sources(toolbox.sources)
            if limit_message:
                st.caption(limit_message)

            st.session_state.messages.append(
                {"role": "assistant", "content": full_response, "sources": toolbox.sources}
            )

        except openai.RateLimitError:  # also raised when the OpenAI account reaches its spend limit
            status.update(label="RamBot is unavailable", state="error")
            st.error("RamBot can't answer right now. Please try again later.")
        except Exception as e:
            status.update(label="Something went wrong", state="error")
            st.error(f"Error: {e}")
