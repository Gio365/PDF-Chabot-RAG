# 📄 DocuChat AI — Advanced RAG PDF Chatbot

Chatbot AI berbasis **Advanced RAG (Retrieval-Augmented Generation)** untuk tanya-jawab langsung dari dokumen PDF menggunakan **Streamlit**, **LangChain**, **FAISS**, **HuggingFace**, dan **Groq**.

## Fitur Utama
- **Hybrid Search (FAISS + BM25)** — menggabungkan pencarian makna (*semantic*) dan kata kunci (*keyword*) dengan Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking** — mengurutkan ulang hasil pencarian (`ms-marco-MiniLM-L-6-v2`) agar konteks yang dikirim ke LLM paling relevan.
- **Query Rewriting** — otomatis menyempurnakan pertanyaan lanjutan berdasarkan riwayat chat.
- **Grounded Citation & Streaming** — jawaban tampil *real-time* beserta sitasi sumber `[nama_file, Page X]`.
- **Upload Multi-PDF & Export Chat** — dukung unggah banyak PDF (maks. 20 MB/file) dan ekspor transkrip chat ke `.md`.

## Tech Stack
- **UI**: Streamlit
- **LLM**: Groq (`openai/gpt-oss-120b`, `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`)
- **Embedding**: HuggingFace `all-MiniLM-L6-v2` (lokal)
- **Vector & Keyword Search**: FAISS + BM25 (`rank-bm25`)
- **Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2`

## Cara Menjalankan di Lokal

1. **Clone repository**
   ```bash
   git clone <url-repository-kamu>
   cd <nama-folder-repo>
   ```

2. **Buat virtual environment & install dependency**
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\Activate.ps1
   # Linux/macOS:
   # source venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Konfigurasi API Key**
   Buat file `.env` di root folder dan isi Groq API Key dari [console.groq.com](https://console.groq.com):
   ```env
   GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
   ```
   *(Opsional: API Key juga bisa dimasukkan langsung lewat sidebar aplikasi.)*

4. **Jalankan aplikasi**
   ```bash
   streamlit run app.py
   ```

## Struktur Proyek
```text
├── app.py                  # Aplikasi utama Streamlit (Advanced RAG)
├── AI_Pdf_ChatBot.ipynb    # Notebook eksperimen RAG
├── requirements.txt        # Daftar library Python
├── .gitignore              # Mengabaikan .env, venv, dan file PDF
└── README.md               # Dokumentasi proyek
```
