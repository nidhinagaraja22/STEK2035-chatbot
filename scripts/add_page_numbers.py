"""Find the PDF page each document chunk came from.

The text extraction joined all pages into one string, so the chunks lost their
page numbers. This looks each chunk up in the original PDFs again and writes
corpus/corpus_v2/chunk_pages.json (chunk_uid -> page).

    python scripts/add_page_numbers.py --pdfs pdfs
"""
import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf

CORPUS = Path("corpus/corpus_v2")
NGRAM = 4


def words(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"-\s*\n\s*", "", text)  # undo line-break hyphens
    return re.findall(r"\w+", text.lower())


def ngrams(tokens):
    return {tuple(tokens[i:i + NGRAM]) for i in range(len(tokens) - NGRAM + 1)}


def page_index(pdf):
    """Map every n-gram to the pages it appears on."""
    index = defaultdict(set)
    with pymupdf.open(pdf) as doc:
        for number, page in enumerate(doc, start=1):
            for gram in ngrams(words(page.get_text())):
                index[gram].add(number)
    return index


def find_page(text, index):
    votes = Counter()
    grams = ngrams(words(text))
    for gram in grams:
        pages = index.get(gram, ())
        for page in pages:
            votes[page] += 1 / len(pages)  # page headers are everywhere, so they count little
    if not votes:
        return None
    page, score = votes.most_common(1)[0]
    return page if score >= 0.2 * len(grams) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdfs", type=Path, default=Path("pdfs"))
    args = parser.parse_args()

    pdfs = {unicodedata.normalize("NFC", p.stem): p for p in args.pdfs.glob("*.pdf")}
    chunks = defaultdict(list)
    with open(CORPUS / "corpus_v2_chunks.jsonl", encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            if chunk["source"] == "document":
                chunks[chunk["origin"]].append(chunk)

    pages = {}
    for origin, doc_chunks in chunks.items():
        pdf = pdfs.get(unicodedata.normalize("NFC", Path(origin).stem))
        if pdf is None:
            print(f"no PDF for {origin}")
            continue
        index = page_index(pdf)
        found = 0
        for chunk in doc_chunks:
            page = find_page(chunk["text"], index)
            if page:
                pages[chunk["chunk_uid"]] = page
                found += 1
        print(f"{found:5d}/{len(doc_chunks):<5d} {origin}")

    out = CORPUS / "chunk_pages.json"
    out.write_text(json.dumps(pages, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(pages)} pages written to {out}")


if __name__ == "__main__":
    main()
