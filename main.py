#!/usr/bin/env python3

import os
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------------------------------
# 1. TEXT EXTRACTION
# --------------------------------------------------------------------------

def extract_text_from_pdf(path):
    """Pull raw text out of every page of a PDF."""
    from PyPDF2 import PdfReader

    reader = PdfReader(path)
    pages_text = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages_text.append(text)
    return "\n".join(pages_text)


def extract_text_from_docx(path):
    """Pull raw text out of every paragraph (and table cell) of a Word doc."""
    import docx

    document = docx.Document(path)
    parts = [p.text for p in document.paragraphs if p.text.strip()]

    # Also grab any text sitting inside tables
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)

    return "\n".join(parts)


def extract_text(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext in (".docx",):
        return extract_text_from_docx(path)
    elif ext == ".txt":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    else:
        raise ValueError(
            f"Unsupported file type '{ext}'. Use a .pdf, .docx, or .txt file."
        )


# --------------------------------------------------------------------------
# 2. CHUNKING — break the document into searchable passages
# --------------------------------------------------------------------------

def split_into_chunks(raw_text, min_words=4):
    """
    Split text into sentence-ish chunks using punctuation + newlines.
    Chunks that are too short (e.g. stray headers/bullets of 1-2 words)
    are dropped since they rarely carry answerable content.
    """
    # Normalise whitespace first
    text = re.sub(r"\s+", " ", raw_text).strip()

    # Split on sentence-ending punctuation while keeping it simple
    # (no external NLTK download needed)
    raw_sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks = []
    for s in raw_sentences:
        s = s.strip()
        if len(s.split()) >= min_words:
            chunks.append(s)

    return chunks


# --------------------------------------------------------------------------
# 3 & 4. INDEXING + RETRIEVAL — TF-IDF and cosine similarity
# --------------------------------------------------------------------------

class DocumentQA:
    def __init__(self, chunks):
        self.chunks = chunks
        # stop_words='english' strips common filler words (the, is, and...)
        # so matching focuses on meaningful terms
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(self.chunks)

    def answer(self, question, top_n=3, min_score=0.05):
        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.matrix).flatten()

        ranked_idx = np.argsort(scores)[::-1][:top_n]
        results = [
            (self.chunks[i], float(scores[i]))
            for i in ranked_idx
            if scores[i] >= min_score
        ]
        return results


# --------------------------------------------------------------------------
# 5. CHAT LOOP
# --------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python doc_chatbot.py <path-to-document.pdf|.docx|.txt>")
        sys.exit(1)

    path = sys.argv[1]
    if not os.path.exists(path):
        print(f"File not found: {path}")
        sys.exit(1)

    print(f"Reading '{path}' ...")
    raw_text = extract_text(path)

    if not raw_text.strip():
        print("Couldn't extract any text from this file. "
              "(If it's a scanned/image PDF, this simple tool can't read it — "
              "it would need OCR, which is a separate step.)")
        sys.exit(1)

    chunks = split_into_chunks(raw_text)
    if not chunks:
        print("No usable text chunks found in the document.")
        sys.exit(1)

    qa = DocumentQA(chunks)
    print(f"Loaded document: {len(chunks)} searchable passages found.")
    print("Ask a question about the document. Type 'exit' to quit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        results = qa.answer(question)

        if not results:
            print("Bot: I couldn't find anything in the document that "
                  "relates closely to that question. Try rephrasing, or "
                  "use words that appear in the document.\n")
            continue

        print("Bot: Here's what I found in the document:")
        for i, (chunk, score) in enumerate(results, start=1):
            print(f"  {i}. (match confidence: {score:.2f}) {chunk}")
        print()


if __name__ == "__main__":
    main()