# RAG Crash Course Mini Project (rebuilt from transcript)

This project mirrors the examples from the "RAG Crash Course for Beginners" transcript:
- Keyword search: TF-IDF, BM25, Hybrid + keyword limitation demo
- Semantic search with Sentence Transformers
- Vector DB with Chroma
- Chunking demos (LangChain splitter + spaCy sentence splitting)
- End-to-end "RAG pipeline" demo (retrieval -> augment -> generate stub)
- Simple caching + error handling demos

## Setup

```bash
cd rag_project
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run

```bash
python 01_keyword_search/tfidf_search.py
python 01_keyword_search/bm25_search.py
python 01_keyword_search/hybrid_search.py
python 01_keyword_search/keyword_limitation_demo.py

python 02_embeddings_semantic_search/embedding_similarity_demo.py
python 02_embeddings_semantic_search/semantic_search_demo.py

python 03_vector_db_chroma/init_vector_db.py
python 03_vector_db_chroma/store_documents.py
python 03_vector_db_chroma/vector_search_demo.py

python 04_chunking/chunking_problem_demo.py
python 04_chunking/basic_chunking.py
python 04_chunking/sentence_chunking.py
python 04_chunking/chunked_vector_search_demo.py

python 05_rag_end_to_end/rag_pipeline_demo.py
python 05_rag_end_to_end/caching_demo.py
python 05_rag_end_to_end/error_handling_demo.py
```

Notes:
- Chroma runs in-memory in these demos.
- The end-to-end demo uses a stub "generate_response" function; you can plug in an LLM API later.
