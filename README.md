# Legacy QA

A chatbot that reads a PDF or Word document and answers questions about it
using classic Information Retrieval, not a language model.

## Why this counts as "no LLM"

There is no call to GPT, Claude, or any neural language model anywhere in
this code. The whole thing is built from:

1. **Text extraction** — `PyPDF2` for PDFs, `python-docx` for Word files.
2. **Chunking** — the document is split into sentence-level passages using
   simple regex/punctuation rules.
3. **TF-IDF vectorization** (`sklearn.feature_extraction.text.TfidfVectorizer`)
   — every passage and every question is turned into a vector of word
   importance scores. This is decades-old statistical NLP, not deep learning.
4. **Cosine similarity** (`sklearn.metrics.pairwise.cosine_similarity`) —
   the question vector is compared against every passage vector, and the
   closest-matching passage(s) are returned as the answer.

This is called a bag-of-words retrival system. 

## Setup

```bash
uv add PyPDF2 python-docx scikit-learn numpy
```

## Usage

```bash
uv run doc_chatbot.py your_document.pdf
uv run python doc_chatbot.py your_document.docx
```

Then just type questions:

```
You: What is the leave policy?
Bot: Here's what I found in the document:
  1. (match confidence: 0.55) Employees are entitled to 18 days of paid annual leave...
```

Type `exit` or `quit` to stop.
