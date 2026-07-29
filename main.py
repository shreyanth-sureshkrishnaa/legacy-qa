#!/usr/bin/env python3

import os
import re
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.prompt import Prompt
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.align import Align
from rich import box

console = Console()

# --------------------------------------------------------------------------
# THEME
# --------------------------------------------------------------------------
BRAND = "bold cyan"
ACCENT = "bold magenta"
DIM = "grey62"
OK = "bold green"
WARN = "bold yellow"
ERR = "bold red"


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
    elif ext == ".docx":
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
    Chunks that are too short (e.g. stray headers/bullets) are dropped
    since they rarely carry answerable content.
    """
    text = re.sub(r"\s+", " ", raw_text).strip()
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

    def matched_keywords(self, question):
        """Return the question's vocabulary that also exists in the index —
        used purely for highlighting, not for scoring."""
        vocab = set(self.vectorizer.get_feature_names_out())
        words = re.findall(r"[a-zA-Z]+", question.lower())
        return {w for w in words if w in vocab}


# --------------------------------------------------------------------------
# PRETTY PRINTING HELPERS
# --------------------------------------------------------------------------

def print_banner():
    banner_text = Text()
    banner_text.append("  LEGACY QA  ", style="bold white on dark_magenta")
    console.print()
    console.print(Align.center(banner_text))
    console.print(
        Align.center(
            Text(
                "a document chatbot with zero LLM involved — TF-IDF + cosine similarity only",
                style=f"italic {DIM}",
            )
        )
    )
    console.print()


def confidence_bar(score, width=20):
    """Render a little colored bar like [███████░░░░░░] for a 0..1 score."""
    filled = int(round(score * width))
    filled = max(0, min(width, filled))
    if score >= 0.5:
        color = "green"
    elif score >= 0.2:
        color = "yellow"
    else:
        color = "red"
    bar = Text()
    bar.append("█" * filled, style=color)
    bar.append("░" * (width - filled), style="grey35")
    return bar


def highlight_chunk(chunk, keywords):
    """Bold + underline any word in the chunk that overlaps the question."""
    text = Text()
    for i, word in enumerate(re.findall(r"\S+|\s+", chunk)):
        bare = re.sub(r"[^a-zA-Z]", "", word).lower()
        if bare and bare in keywords:
            text.append(word, style="bold underline yellow")
        else:
            text.append(word, style="white")
    return text


def print_results(results, keywords):
    table = Table(
        show_header=True,
        header_style=BRAND,
        box=box.ROUNDED,
        border_style="grey42",
        expand=True,
        pad_edge=False,
    )
    table.add_column("#", style=ACCENT, width=3, justify="center")
    table.add_column("Confidence", width=24)
    table.add_column("Matched passage", ratio=1)

    for i, (chunk, score) in enumerate(results, start=1):
        table.add_row(
            str(i),
            confidence_bar(score),
            highlight_chunk(chunk, keywords),
        )

    console.print(table)


def print_no_match():
    console.print(
        Panel(
            "I couldn't find anything in the document closely related to that "
            "question.\nTry rephrasing, or use words that actually appear in "
            "the document.",
            title="No match",
            title_align="left",
            border_style=WARN,
            box=box.ROUNDED,
        )
    )


def print_error(msg):
    console.print(Panel(msg, title="Error", title_align="left", border_style=ERR, box=box.ROUNDED))


# --------------------------------------------------------------------------
# 5. CHAT LOOP
# --------------------------------------------------------------------------

def main():
    print_banner()

    if len(sys.argv) < 2:
        print_error(
            "Usage: python legacy_qa.py <path-to-document.pdf|.docx|.txt>"
        )
        sys.exit(1)

    path = sys.argv[1]
    if not os.path.exists(path):
        print_error(f"File not found: {path}")
        sys.exit(1)

    with Progress(
        SpinnerColumn(style=BRAND),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task(f"Reading [bold]{os.path.basename(path)}[/bold] ...", total=None)
        try:
            raw_text = extract_text(path)
        except Exception as e:
            progress.stop()
            print_error(str(e))
            sys.exit(1)
        time.sleep(0.3)  # let the spinner actually be visible for tiny files

        progress.update(task, description="Chunking document into passages ...")
        if not raw_text.strip():
            progress.stop()
            print_error(
                "Couldn't extract any text from this file.\n"
                "If it's a scanned/image PDF, this tool can't read it — "
                "that would need OCR, which is a separate step."
            )
            sys.exit(1)

        chunks = split_into_chunks(raw_text)
        time.sleep(0.2)

        progress.update(task, description="Building TF-IDF index ...")
        if not chunks:
            progress.stop()
            print_error("No usable text chunks found in the document.")
            sys.exit(1)

        qa = DocumentQA(chunks)
        time.sleep(0.2)

    console.print(
        Panel(
            f"[bold]{os.path.basename(path)}[/bold] indexed successfully.\n"
            f"[{DIM}]{len(chunks)} searchable passages found.[/{DIM}]",
            border_style=OK,
            box=box.ROUNDED,
        )
    )
    console.print(f"[{DIM}]Ask a question about the document. Type 'exit' or 'quit' to stop.[/{DIM}]\n")

    while True:
        try:
            question = Prompt.ask(f"[{BRAND}]You[/{BRAND}]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print(f"\n[{ACCENT}]Goodbye![/{ACCENT}]")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            console.print(f"[{ACCENT}]Goodbye![/{ACCENT}]")
            break

        results = qa.answer(question)
        keywords = qa.matched_keywords(question)

        console.print(f"[{ACCENT}]Bot[/{ACCENT}] searched {len(chunks)} passages:")
        if not results:
            print_no_match()
        else:
            print_results(results, keywords)
        console.print()


if __name__ == "__main__":
    main()