import os
import re
import time
import tempfile
import streamlit as st
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

st.set_page_config(page_title="PDF Chat — Advanced RAG", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Loading Cross-Encoder reranker...")
def get_reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def build_index_from_paths(pdf_paths, chunk_size: int = 1000, chunk_overlap: int = 200):
    documents = []
    for path, display_name in pdf_paths:
        loader = PyPDFLoader(path)
        loaded_docs = loader.load()
        for doc in loaded_docs:
            doc.metadata["display_source"] = display_name
        documents.extend(loaded_docs)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    docs = text_splitter.split_documents(documents)
    docs = [d for d in docs if d.page_content and d.page_content.strip()]
    if not docs:
        raise ValueError(
            "Tidak ada teks yang bisa dibaca dari PDF tersebut. "
            "Kemungkinan PDF berupa hasil scan/gambar (butuh OCR)."
        )

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(docs, embeddings)

    # Build BM25 index for Hybrid Search
    tokenized_corpus = [tokenize(d.page_content) for d in docs]
    bm25 = BM25Okapi(tokenized_corpus)

    return vectorstore, bm25, docs, len(documents), len(docs)


def hybrid_retrieve(
    query: str,
    vectorstore,
    bm25,
    all_docs,
    top_k: int = 4,
    use_hybrid: bool = True,
    use_reranker: bool = True,
):
    candidate_k = max(top_k * 3, 12) if use_reranker else top_k

    # 1. Dense semantic search (FAISS)
    dense_docs = vectorstore.similarity_search(query, k=candidate_k)

    if not use_hybrid:
        candidates = dense_docs
    else:
        # 2. Sparse keyword search (BM25)
        query_tokens = tokenize(query)
        bm25_scores = bm25.get_scores(query_tokens)
        top_bm25_indices = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )[:candidate_k]
        sparse_docs = [all_docs[i] for i in top_bm25_indices if bm25_scores[i] > 0]

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_k = 60
        doc_scores = {}
        doc_map = {}

        for rank, doc in enumerate(dense_docs):
            key = (doc.metadata.get("display_source"), doc.metadata.get("page"), doc.page_content[:120])
            doc_map[key] = doc
            doc_scores[key] = doc_scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)

        for rank, doc in enumerate(sparse_docs):
            key = (doc.metadata.get("display_source"), doc.metadata.get("page"), doc.page_content[:120])
            doc_map[key] = doc
            doc_scores[key] = doc_scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)

        sorted_keys = sorted(doc_scores.keys(), key=lambda k: doc_scores[k], reverse=True)
        candidates = [doc_map[k] for k in sorted_keys[:candidate_k]]

    # 4. Optional Cross-Encoder Reranking
    if use_reranker and candidates:
        reranker = get_reranker()
        pairs = [(query, doc.page_content) for doc in candidates]
        scores = reranker.predict(pairs)
        scored_docs = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [(doc, float(score)) for doc, score in scored_docs[:top_k]]

    return [(doc, None) for doc in candidates[:top_k]]


def rewrite_query(llm, query: str, chat_history: list[tuple[str, str]]) -> str:
    if not chat_history:
        return query
    recent_history = chat_history[-4:]
    history_text = "\n".join(
        [f"User: {q}\nAssistant: {a[:300]}" for q, a in recent_history]
    )
    messages = [
        SystemMessage(
            content=(
                "Rewrite the user's latest question into a clear, standalone search query "
                "using the conversation history if needed. Return ONLY the rewritten query, nothing else."
            )
        ),
        HumanMessage(content=f"History:\n{history_text}\n\nLatest question: {query}"),
    ]
    rewritten = llm.invoke(messages).content.strip()
    return rewritten if rewritten else query


def format_context(scored_docs) -> str:
    blocks = []
    for idx, (doc, _) in enumerate(scored_docs, start=1):
        file_name = doc.metadata.get("display_source") or doc.metadata.get("source", "Unknown")
        page_num = doc.metadata.get("page", 0) + 1
        blocks.append(f"[{idx}] Source: {file_name}, Page {page_num}\n{doc.page_content}")
    return "\n\n---\n\n".join(blocks)


def stream_grounded_answer(llm, query: str, context: str, chat_history: list[tuple[str, str]]):
    recent_history = chat_history[-4:]
    history_text = "\n".join(
        [f"User: {q}\nAssistant: {a[:400]}" for q, a in recent_history]
    )

    system_prompt = (
        "You are a precise AI Research Assistant. Answer the user's question ONLY using the "
        "provided document context. Always cite your sources inline like [filename, Page X]. "
        "If the context does not contain enough information to answer, clearly state that "
        "the information is not found in the uploaded documents. Respond in the same language "
        "as the user's question."
    )

    user_prompt = f"""Document Context:
{context}

Conversation History:
{history_text if history_text else "None"}

Question: {query}"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    for chunk in llm.stream(messages):
        if chunk.content:
            yield chunk.content


def export_chat_markdown(messages) -> str:
    lines = ["# DocuChat AI — Chat Transcript\n"]
    for msg in messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"## {role}\n{msg['content']}\n")
    return "\n".join(lines)


# --- Session State Initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "bm25" not in st.session_state:
    st.session_state.bm25 = None
if "all_docs" not in st.session_state:
    st.session_state.all_docs = None
if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = None

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Configuration")

    server_api_key = os.getenv("GROQ_API_KEY", "")
    if not server_api_key:
        try:
            server_api_key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            server_api_key = ""

    if server_api_key:
        st.success("🔑 GROQ API Key aktif (dari server)")
        user_api_key = st.text_input(
            "Atau pakai GROQ API Key sendiri (opsional)",
            value="",
            type="password",
            placeholder="Kosongkan untuk pakai key server",
        )
        groq_api_key = user_api_key.strip() if user_api_key.strip() else server_api_key
    else:
        groq_api_key = st.text_input(
            "GROQ API Key",
            value="",
            type="password",
            placeholder="Paste your GROQ API key here",
        ).strip()

    model_name = st.selectbox(
        "Model",
        options=[
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
        ],
        index=0,
    )

    with st.expander("🧠 Advanced RAG Settings", expanded=False):
        use_hybrid = st.toggle("Hybrid Search (FAISS + BM25)", value=True)
        use_reranker = st.toggle("Cross-Encoder Reranker", value=True)
        use_query_rewrite = st.toggle("Query Rewriting (Follow-ups)", value=True)
        top_k = st.slider("Top-K Sources", min_value=2, max_value=8, value=4)
        chunk_size = st.slider("Chunk Size", min_value=500, max_value=2000, value=1000, step=100)

    st.divider()
    st.header("📚 Documents")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    use_default = st.checkbox(
        "Use default local PDFs (paper.pdf, RAG+Paper.pdf)",
        value=not bool(uploaded_files),
    )

    if st.button("🔄 Process Documents", use_container_width=True, type="primary"):
        pdf_paths = []
        temp_files = []
        max_file_size_mb = 20

        try:
            if uploaded_files:
                for uf in uploaded_files:
                    if uf.size > max_file_size_mb * 1024 * 1024:
                        st.error(f"'{uf.name}' exceeds the {max_file_size_mb} MB limit.")
                        st.stop()
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
                    tmp.write(uf.getvalue())
                    tmp.close()
                    temp_files.append(tmp.name)
                    pdf_paths.append((tmp.name, uf.name))

            if use_default:
                for local_file in ["paper.pdf", "RAG+Paper.pdf"]:
                    if os.path.exists(local_file):
                        pdf_paths.append((local_file, local_file))

            if not pdf_paths:
                st.error("Please upload at least one PDF or enable default local PDFs.")
            else:
                with st.spinner("Processing PDFs & building Hybrid Index (FAISS + BM25)..."):
                    vs, bm25, all_docs, num_pages, num_chunks = build_index_from_paths(
                        pdf_paths, chunk_size=chunk_size, chunk_overlap=int(chunk_size * 0.2)
                    )
                    st.session_state.vectorstore = vs
                    st.session_state.bm25 = bm25
                    st.session_state.all_docs = all_docs
                    st.session_state.doc_stats = (len(pdf_paths), num_pages, num_chunks)
                    st.session_state.messages = []
                    st.session_state.chat_history = []
                st.success("Documents indexed!")
        except ValueError as e:
            st.error(str(e))
        finally:
            for path in temp_files:
                if os.path.exists(path):
                    os.remove(path)

    if st.session_state.doc_stats:
        n_files, n_pages, n_chunks = st.session_state.doc_stats
        st.caption(f"✅ Indexed: **{n_files}** PDF(s) | **{n_pages}** pages | **{n_chunks}** chunks")

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.messages = []
            st.session_state.chat_history = []
            st.rerun()
    with col2:
        if st.session_state.messages:
            st.download_button(
                "💾 Export",
                data=export_chat_markdown(st.session_state.messages),
                file_name="chat_transcript.md",
                mime="text/markdown",
                use_container_width=True,
            )

# --- Main Area ---
st.title("📄 DocuChat AI — Advanced RAG")
st.caption("Hybrid Search (FAISS + BM25) • Cross-Encoder Reranking • Grounded Citations • Streaming")

if not groq_api_key:
    st.info("Please enter your **GROQ API Key** in the sidebar (or set `GROQ_API_KEY` in `.env`).")
    st.stop()

if st.session_state.vectorstore is None:
    st.info("Click **🔄 Process Documents** in the sidebar to index your PDFs and start chatting.")
    st.stop()

# Render previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])
        if msg.get("sources"):
            with st.expander("🔎 Source Documents"):
                for src in msg["sources"]:
                    score_str = f" | Relevance: `{src['score']:.2f}`" if src["score"] is not None else ""
                    st.markdown(f"**{src['file']}** — Page {src['page']}{score_str}")
                    st.caption(src["snippet"])

# Chat input
query = st.chat_input("Ask a question about your PDFs...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        try:
            t0 = time.perf_counter()
            llm = ChatGroq(
                groq_api_key=groq_api_key,
                model_name=model_name,
                temperature=0,
            )

            # Step 1: Optional Query Rewriting
            search_query = query
            if use_query_rewrite and st.session_state.chat_history:
                with st.spinner("Refining search query..."):
                    search_query = rewrite_query(llm, query, st.session_state.chat_history)

            # Step 2: Hybrid Retrieval + Cross-Encoder Reranking
            with st.spinner("Searching & reranking relevant passages..."):
                scored_docs = hybrid_retrieve(
                    search_query,
                    st.session_state.vectorstore,
                    st.session_state.bm25,
                    st.session_state.all_docs,
                    top_k=top_k,
                    use_hybrid=use_hybrid,
                    use_reranker=use_reranker,
                )
            retrieval_ms = (time.perf_counter() - t0) * 1000

            context = format_context(scored_docs)

            # Step 3: Stream Grounded Answer
            answer = st.write_stream(
                stream_grounded_answer(llm, query, context, st.session_state.chat_history)
            )
            total_s = time.perf_counter() - t0

            mode_label = "Hybrid (FAISS+BM25)" if use_hybrid else "Vector (FAISS)"
            rerank_label = " + Reranker" if use_reranker else ""
            meta_info = f"⚡ {mode_label}{rerank_label} • Retrieval: {retrieval_ms:.0f}ms • Total: {total_s:.2f}s"
            if search_query != query:
                meta_info += f" • Rewritten query: *\"{search_query}\"*"
            st.caption(meta_info)

            sources = []
            for doc, score in scored_docs:
                file_name = doc.metadata.get("display_source") or doc.metadata.get("source", "Unknown")
                page_num = doc.metadata.get("page", 0) + 1
                snippet = doc.page_content[:300].replace("\n", " ").strip() + "..."
                sources.append(
                    {"file": file_name, "page": page_num, "snippet": snippet, "score": score}
                )

            if sources:
                with st.expander("🔎 Source Documents"):
                    for src in sources:
                        score_str = f" | Relevance: `{src['score']:.2f}`" if src["score"] is not None else ""
                        st.markdown(f"**{src['file']}** — Page {src['page']}{score_str}")
                        st.caption(src["snippet"])

            st.session_state.chat_history.append((query, answer))
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "meta": meta_info,
                }
            )
        except Exception as e:
            st.error(f"Failed to generate response: {e}")
