# Search improvements for later

Search works, but it is basic and has only been tried on three small files. Today: pieces of about
1,000 characters, `text-embedding-3-small`, cosine similarity in Chroma, and the best 6 pieces that
score at least 0.25 (`app/rag/vector_store.py`, `app/services/chat.py`, `app/core/config.py`).

Known weakness: the cut-off is fragile. With real embeddings, the right page for "What does super()
do?" scored 0.31, while a question the file does not answer scored 0.33. The tutor may say it could
not find something that is there.

In this order, keeping a change only if the numbers improve:

1. **Test set.** About 50 questions over longer, realistic files, some with no answer in them.
   Measure how often the right page is found, how often the tutor wrongly refuses, and the delay.
2. **Keyword search** next to the current search, for exact names, codes and terms.
3. **Reranking** of the combined results, and a cut-off based on its scores. Check the added delay:
   first words now take about 1.3 s.
4. **Split by headings**, and add the heading to each piece. Keep tables whole.
5. **Scanned pages and diagrams.** Scanned PDFs are rejected today, and pictures in documents are
   ignored. Needed only if users upload them.
6. **A larger embedding model.** Every file must be processed again after changing it.
