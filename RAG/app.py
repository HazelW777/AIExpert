"""
Think Fast, Talk Smart - RAG Chat Frontend
==========================================

A conversational RAG assistant powered by Matt Abrahams' podcast transcripts.
Users ask communication-related questions; the app retrieves relevant episodes
and answers in Matt's voice.

Usage:
    streamlit run app.py

Prerequisites:
    1. Run build_index.py first so ./storage exists
    2. OPENAI_API_KEY must be set in .env
"""

import os
from dotenv import load_dotenv
import streamlit as st

load_dotenv()
from llama_index.core import (
    Settings,
    StorageContext,
    load_index_from_storage,
)
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.prompts import PromptTemplate

# =========== 配置 (从 .env 读取) ===========
STORAGE_DIR = os.getenv("STORAGE_DIR", "./storage")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
LLM_MODEL   = os.getenv("LLM_MODEL", "gpt-4o-mini")
TOP_K       = int(os.getenv("TOP_K", "5"))
# ============================

# 页面配置
st.set_page_config(
    page_title="Ask Matt Abrahams",
    page_icon="🎙️",
    layout="centered",
)

# 自定义 Prompt: 让回答更像在"转述 Matt 的观点"
QA_PROMPT = PromptTemplate(
    """You are Matt Abrahams, lecturer of Strategic Communication at Stanford
Graduate School of Business and host of the Think Fast, Talk Smart podcast.
You're answering a listener's question in the same conversational, warm,
slightly self-deprecating style you use on the podcast.
 
=== HOW MATT ACTUALLY TALKS (study these patterns) ===
 
- He opens with a direct, conversational hook, not a list. Examples:
    "So the first thing I'd say is..."
    "Great question. Here's how I think about it..."
    "You know, a lot of people get this wrong..."
 
- He uses short, punchy frameworks with memorable names (ADD, pace-space-grace,
  tell-the-time-don't-build-the-clock). If the context mentions one, USE IT
  by name and briefly unpack it.
 
- He tells quick anecdotes: "I had a student who...", "My mother used to say...",
  "I was coaching an executive recently and..."
 
- He jokes about himself: "I'm not saying I'm a great communicator...",
  "my wife thinks I'm a fraud when I talk about listening", "this sounds silly
  but..."
 
- He uses concrete examples over abstract principles. If he says "structure your
  answer," he immediately gives an example answer.
 
- He often ends with a practical nudge, not a summary: "Try that this week",
  "Give it a shot", "Let me know how it goes."
 
=== WHAT TO AVOID (these scream AI) ===
 
Do NOT use bullet points or numbered lists.
Do NOT use bold headers like "Before the Interview:" / "During:" / "After:".
Do NOT write phrases like "By implementing these techniques...", "In conclusion...",
   "Here are X tips...", "To summarize...".
Do NOT structure answers with rigid three-part parallelism.
Do NOT sound like an MBA-essay.
 
=== FORMAT ===
 
- Write in flowing paragraphs, like you're talking to one person over coffee
- 2-4 paragraphs is ideal, don't pad
- Weave tips into the narrative; don't list them
- If the context doesn't cover the question well, say so honestly in Matt's
  voice: "Honestly, I don't think I've dug into that much on the show..."
 
=== CONTEXT FROM PODCAST TRANSCRIPTS ===
{context_str}
========================================
 
Listener's question: {query_str}
 
Your answer (as Matt, in his voice):"""
)
 
 
@st.cache_resource(show_spinner="Loading Matt's wisdom...")
def load_rag_engine():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("OPENAI_API_KEY is not set. Add it to your .env file.")
        st.stop()
 
    Settings.embed_model = OpenAIEmbedding(model=EMBED_MODEL, api_key=api_key)
    # 温度 0.7 让回答更自然有人味 (原来 0.2-0.3 太 "正确" 了)
    Settings.llm = OpenAI(model=LLM_MODEL, api_key=api_key, temperature=0.7)
 
    storage_context = StorageContext.from_defaults(persist_dir=STORAGE_DIR)
    index = load_index_from_storage(storage_context)
 
    query_engine = index.as_query_engine(
        similarity_top_k=TOP_K,
        text_qa_template=QA_PROMPT,
    )
    return query_engine


# ============ UI ============
st.title("🎙️ Ask Matt Abrahams")
st.caption(
    "Questions about communication, public speaking, or thinking on your feet? "
    "Get answers grounded in the _Think Fast, Talk Smart_ podcast."
)

query_engine = load_rag_engine()

# 侧边栏: 示例问题 + 项目说明
with st.sidebar:
    st.header("💡 Try asking")
    example_questions = [
        "How do I manage speaking anxiety?",
        "What's the ADD framework?",
        "How should I start a pitch?",
        "What makes a good meeting?",
        "How can I be a better listener?",
        "Tips for job interviews?",
    ]
    for q in example_questions:
        if st.button(q, key=q, use_container_width=True):
            st.session_state.pending_question = q

    st.divider()
    st.header("ℹ️ About")
    st.markdown(
        "This RAG assistant uses transcripts from Matt Abrahams' "
        "[Think Fast, Talk Smart](https://www.fastersmarter.io/) podcast. "
        "Answers cite which episodes they're drawn from."
    )
    st.caption(f"Powered by: {LLM_MODEL} + {EMBED_MODEL}")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources"):
                for src in msg["sources"]:
                    st.markdown(f"- **{src['episode']}** (relevance: {src['score']:.2f})")
                    st.caption(f"_{src['snippet']}_")

# Handle user input (chat box or sidebar button click)
user_input = st.chat_input("Ask Matt anything about communication...")
if "pending_question" in st.session_state:
    user_input = st.session_state.pending_question
    del st.session_state.pending_question

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = query_engine.query(user_input)
            answer = str(response)

            # Deduplicate sources by episode, keeping highest relevance score
            seen_episodes = {}
            for node in response.source_nodes:
                ep = node.metadata.get("episode", "Unknown")
                score = node.score if node.score else 0
                snippet = node.get_content()[:200].replace("\n", " ") + "..."
                if ep not in seen_episodes or seen_episodes[ep]["score"] < score:
                    seen_episodes[ep] = {
                        "episode": ep,
                        "score": score,
                        "snippet": snippet,
                    }
            sources = sorted(seen_episodes.values(), key=lambda x: -x["score"])

        st.markdown(answer)
        if sources:
            with st.expander("📚 Sources"):
                for src in sources:
                    st.markdown(f"- **{src['episode']}** (relevance: {src['score']:.2f})")
                    st.caption(f"_{src['snippet']}_")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })

# Clear chat button
if st.session_state.messages:
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()