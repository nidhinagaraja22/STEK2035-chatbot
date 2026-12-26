"""Documents that are added while the chatbot is running.

Each one is stored as two files in corpus/added: <id>.json with the text chunks
and <id>.npy with their embeddings. The original corpus is never changed.
"""
import json
import re
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pymupdf

ADDED = Path("corpus/added")
CHUNK_WORDS = 130    # about 240 E5 tokens, same size as the chunks in corpus_v2
OVERLAP_WORDS = 20
KNOWN_SHARE = 0.8    # reject a PDF if this much of its text is already in the corpus
LEVEL = {"official": 2, "citizens": 4}

# not after "z. B." or "2. Sitzung"
SENTENCE_END = re.compile(r"(?<!\b\w\.)(?<!\d\.)(?<=[.!?])\s+(?=[A-ZÄÖÜ„\"(])")


class Rejected(ValueError):
    """The document can't be added. The message is shown to the person uploading it."""


def read_pages(data):
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise Rejected("Das PDF ist mit einem Passwort geschützt.")
            pages = [page.get_text() for page in pdf]
    except pymupdf.FileDataError as error:
        raise Rejected("Die Datei ist kein lesbares PDF.") from error

    # headers and footers: the same line on more than half of the pages, apart from the page number
    lines = [[line.strip() for line in unicodedata.normalize("NFC", text).split("\n")] for text in pages]
    pattern = [[re.sub(r"\d+", "#", line) for line in page] for page in lines]
    pages_with = Counter(p for page in pattern for p in set(page))
    limit = max(3, len(pages) / 2)
    texts = []
    for page, patterns in zip(lines, pattern, strict=True):
        text = "\n".join(line for line, p in zip(page, patterns, strict=True) if line and pages_with[p] <= limit)
        text = re.sub(r"([a-zäöüß])-\n([a-zäöüß])", r"\1\2", text)
        text = re.sub(r"\.{4,}", " ", text)  # dotted lines in tables of contents
        texts.append(" ".join(text.split()))
    if sum(len(t) for t in texts) < 200:
        raise Rejected("Im PDF ist kein Text. Wahrscheinlich ist es ein Scan.")
    return texts


def split(pages):
    """Split into chunks of whole sentences. Returns (text, page) pairs."""
    sentences = []
    for number, text in enumerate(pages, start=1):
        for sentence in SENTENCE_END.split(text):
            words = sentence.split()
            # lists without full stops come out as one huge sentence
            for i in range(0, len(words), CHUNK_WORDS):
                sentences.append((words[i:i + CHUNK_WORDS], number))

    chunks, current = [], []
    for sentence in sentences:
        if current and sum(len(w) for w, _ in current) + len(sentence[0]) > CHUNK_WORDS:
            chunks.append(current)
            overlap = []
            while current and sum(len(w) for w, _ in overlap) + len(current[-1][0]) <= OVERLAP_WORDS:
                overlap.insert(0, current[-1])
                current = current[:-1]
            current = overlap
        current.append(sentence)
    if current:
        chunks.append(current)

    result = []
    for chunk in chunks:
        words_on_page = Counter()
        for words, number in chunk:
            words_on_page[number] += len(words)
        result.append((" ".join(w for words, _ in chunk for w in words), words_on_page.most_common(1)[0][0]))
    return result


def ngrams(text):
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + 4]) for i in range(len(words) - 3)}


def known_share(pages, corpus_texts):
    new = set().union(*map(ngrams, pages))
    known = set()
    for text in corpus_texts:
        known |= new & ngrams(text)
    return len(known) / max(len(new), 1)


def make_id(title, published):
    text = unicodedata.normalize("NFKD", title.lower().replace("ß", "ss")).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:60]
    return f"{slug}-{published[:4]}" if published and published[:4] not in slug else slug


def add(data, filename, title, side, published, url, embed, corpus_texts, folder=ADDED):
    pages = read_pages(data)
    if known_share(pages, corpus_texts) > KNOWN_SHARE:
        raise Rejected("Dieses Dokument ist schon enthalten.")
    document_id = make_id(title, published)
    if not document_id or (folder / f"{document_id}.json").exists():
        raise Rejected("Es gibt schon ein Dokument mit diesem Titel und Jahr.")

    chunks = [{
        "chunk_uid": f"added::{document_id}::{n}",
        "source": "added",
        "origin": filename,
        "chunk_id": n,
        "text": text,
        "page": page,
        "document_id": document_id,
        "document_title": title,
        "source_url": url,
        "publication_date": published,
        "authority_level": LEVEL[side],
        "is_citizen_opinion": side == "citizens",
        "added": date.today().isoformat(),
    } for n, (text, page) in enumerate(split(pages))]
    vectors = embed([f"passage: {c['text']}" for c in chunks])

    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{document_id}.npy", np.asarray(vectors, dtype="float32"))
    # written last, load() only looks for the json
    (folder / f"{document_id}.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    return document_id


def load(folder=ADDED):
    for path in sorted(folder.glob("*.json")):
        yield json.loads(path.read_text(encoding="utf-8")), np.load(path.with_suffix(".npy"))


def remove(document_id, folder=ADDED):
    if document_id not in {path.stem for path in folder.glob("*.json")}:
        return False
    (folder / f"{document_id}.json").unlink()
    (folder / f"{document_id}.npy").unlink()
    return True
