# Search improvements for later

Today: pieces of about 1,000 characters, searched in PostgreSQL in two ways: by meaning
(`text-embedding-3-small`, cosine similarity) and by keywords (BM25). Reciprocal rank fusion combines
the best 50 of each, and the tutor gets the top 6 (`app/rag/vector_store.py`). It answers only if a
piece scores at least 0.25 in meaning or has all the keywords of the question.

Known weakness: the 0.25 cut-off is fragile. With real embeddings, the right page for "What does
super() do?" scored 0.31, while a question the file does not answer scored 0.33. Keywords now rescue
exact terms, but the tutor may still try to answer something the files do not cover.

In this order, keeping a change only if the numbers improve:

1. **Test set.** About 50 questions over longer, realistic files, some with no answer in them.
   Measure how often the right page is found, how often the tutor wrongly refuses, and the delay.
2. **Reranking** of the combined results, and a cut-off based on its scores. Check the added delay:
   first words now take about 1.3 s.
3. **Split by headings**, and add the heading to each piece. Keep tables whole.
4. **Scanned pages and diagrams.** Scanned PDFs are rejected today, and pictures in documents are
   ignored. Needed only if users upload them.
5. **A larger embedding model.** Every file must be processed again after changing it.
