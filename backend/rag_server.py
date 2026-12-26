"""STEK 2035 backend. Run from the repo root:

    uvicorn backend.rag_server:app --port 8000

Needs Ollama running. The model can be changed with OLLAMA_MODEL=mistral.
New documents can be added while it runs if STEK_ADMIN_TOKEN is set.
"""
import os
import re
import secrets
from datetime import date
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import requests
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend import documents, language
from backend.check import SENTENCE_END, check, past_plans, possible_plans, some_not_many
from backend.retrieval import Retriever, asks_for_opinions, for_the_city, is_vague

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:32b")
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
MAX_UPLOAD = 60 * 1024 * 1024
STATIC = Path(__file__).parent / "static"
FRESH = {"Cache-Control": "no-cache"}  # otherwise the browser keeps showing the old page after an update

OFFICIAL_PROMPT = """Auszüge aus Dokumenten der Stadt Heidelberg:

{context}

Beantworte die Frage nur mit diesen Auszügen.
Regeln:
- Drei bis fünf kurze, vollständige Sätze. Keine Überschrift, keine Liste.
- Beginn mit dem Stadtentwicklungskonzept 2035, wenn es etwas zur Frage sagt. Nenne konkrete Ziele und Zahlen.
- Bleib nah am Wortlaut der Auszüge und erfinde nichts dazu.
- Schreib Zahlen eindeutig, zum Beispiel: Der Anteil liegt bei 56 Prozent.
- Ans Ende jedes Satzes kommt die Nummer des Auszugs in eckigen Klammern, zum Beispiel: Die Stadt baut neue Radwege [2].
- Wenn sich Auszüge widersprechen, gilt das Stadtentwicklungskonzept 2035, danach der neuere Auszug.
- Wir haben das Jahr {year}. Pläne für frühere Jahre stehen in der Vergangenheit, zum Beispiel: Für 2020 war ein Radweg geplant [2].
- Wenn ein Auszug "kann" oder "könnte" sagt, schreib das auch so und mach daraus keinen Plan.
- Nenne keine Gründe und Ziele, die nicht im Auszug stehen.
- Lass Auszüge weg, die nicht zur Frage passen. Wenn keiner passt, sag das in einem Satz.

Frage: {question}
Antwort:"""

CITIZEN_PROMPT = """Auszüge aus der Bürgerbeteiligung in Heidelberg:

{context}

Fasse zusammen, was die Teilnehmenden zu dieser Frage gesagt haben. Nutze nur diese Auszüge.
Regeln:
- Drei bis fünf kurze, vollständige Sätze. Keine Überschrift, keine Liste.
- Es sind Meinungen und Wünsche, keine Beschlüsse.
- Jede Einzelmeinung ist von einer anderen Person. Fass nie zwei davon zu einer Person zusammen.
- Bei einer Einzelmeinung schreib "Eine Person", zum Beispiel: Eine Person wünscht sich mehr Radwege [2].
- Übernimm Orte genau, auch wenn die Frage einen anderen Ort nennt.
- Schreib "viele" nur, wenn das im Auszug steht. Sagen es mehrere Auszüge, schreib "Mehrere".
- Bleib nah am Wortlaut der Auszüge und erfinde nichts dazu.
- Schreib Zahlen eindeutig, zum Beispiel: Der Anteil liegt bei 56 Prozent.
- Ans Ende jedes Satzes kommt die Nummer des Auszugs in eckigen Klammern.
- Wenn sich Aussagen widersprechen, nenne beide Seiten.
- Dreh keine Aussage um. Kritik bleibt Kritik.
- Lass Auszüge weg, die nicht zur Frage passen. Wenn keiner passt, sag das in einem Satz.

Frage: {question}
Zusammenfassung:"""


class Question(BaseModel):
    message: str = Field(min_length=2, max_length=500)
    language: Literal["de", "einfach", "en"] = "de"


class ChatRequest(Question):
    top_k: int | None = Field(default=None, ge=1, le=10)
    topic: int | None = None


class Source(BaseModel):
    origin: str
    chunk_id: int
    title: str
    published: str
    page: int | None
    url: str
    authority_level: int
    score: float
    text: str


class Answer(BaseModel):
    reply: str
    original: str | None = None  # the checked German text if reply is a translation
    removed: list[str] = []  # what the sources didn't support
    sources: list[Source]
    side: Literal["official", "citizens"]


class Comparison(BaseModel):
    official: Answer
    citizens: Answer


class Topic(BaseModel):
    id: int
    label: str
    top_words: list[str]
    chunk_count: int


class Document(BaseModel):
    id: str
    title: str
    side: Literal["official", "citizens"]
    published: str
    url: str
    chunks: int
    added: str | None  # only for documents that were added later


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer  # slow import, not needed in the tests
    model = SentenceTransformer(EMBEDDING_MODEL)
    return lambda text: model.encode(text, normalize_embeddings=True)


@lru_cache(maxsize=1)
def get_retriever():
    return Retriever(get_embedder(), added=documents.ADDED)


def ask_ollama(prompt):
    try:
        response = requests.post(f"{OLLAMA_URL}/api/generate", timeout=120,
                                 json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False, "keep_alive": "30m",
                                       # 0: always the most likely word. The default of 0.8 makes small models invent words.
                                       "options": {"temperature": 0, "num_ctx": 4096}})
        response.raise_for_status()
    except requests.RequestException as error:
        raise HTTPException(503, f"Language model not reachable: {error}") from error
    return response.json()["response"].strip()


def german_version(question, wanted):
    """The documents are German, so an English question has to be translated before searching."""
    found = language.language_of(question)
    if found == "de" or (found is None and wanted != "en"):
        return question
    german = ask_ollama(language.TO_GERMAN.format(text=question))
    return german if 0 < len(german) <= 2 * len(question) + 50 else question  # otherwise it answered the question


def as_source(chunk):
    url = chunk["source_url"]
    if chunk["page"] and url:
        url += f"#page={chunk['page']}"
    return Source(origin=chunk["origin"], chunk_id=chunk["chunk_id"], title=chunk["document_title"],
                  published=chunk["publication_date"], page=chunk["page"], url=url, authority_level=chunk["authority_level"],
                  score=chunk["score"], text=chunk["text"])


def source_name(chunk):
    year = chunk["publication_date"][:4]
    title = chunk["document_title"]
    if chunk["authority_level"] == 5:
        title += ", Einzelmeinung"
    if not year:
        return f"{title} (ohne Datum)"
    return title if year in title else f"{title} ({year})"


def rewrite(text, wanted):
    """Translate or simplify. If something went wrong, do it sentence by sentence and keep the German where it fails again."""
    result = ask_ollama(language.rewrite_prompt(text, wanted))
    if language.same_content(text, result, wanted):
        return result
    sentences = SENTENCE_END.split(text)
    results = [ask_ollama(language.rewrite_prompt(sentence, wanted)) for sentence in sentences]
    return " ".join(new if language.same_content(old, new, wanted) else old
                    for old, new in zip(sentences, results, strict=True))


def answer(question, wanted, retriever, citizens, **search):
    side = "citizens" if citizens else "official"
    chunks = retriever.search(question, citizens=citizens, **search)
    if not chunks:
        return Answer(reply=language.NOTHING_FOUND[wanted], sources=[], side=side)
    if citizens:
        chunks = retriever.single_comments(chunks, question)
    context = "\n\n".join(f"[{n}] {source_name(c)}: {c['text']}" for n, c in enumerate(chunks, start=1))
    reply = ask_ollama((CITIZEN_PROMPT if citizens else OFFICIAL_PROMPT).format(
        context=context, question=question, year=date.today().year))
    reply, removed = check(reply, chunks, retriever.vocabulary, question)
    reply = some_not_many(reply, chunks) if citizens else past_plans(possible_plans(reply, chunks), date.today().year)
    original = None
    if not reply:
        reply = language.UNCLEAR[wanted]
    elif wanted in language.REWRITE:
        original, reply = reply, rewrite(reply, wanted)
    return Answer(reply=reply, original=original, removed=removed, sources=[as_source(c) for c in chunks], side=side)


app = FastAPI(title="STEK 2035")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000"],
                   allow_methods=["*"], allow_headers=["*"])
Search = Annotated[Retriever, Depends(get_retriever)]
changing_documents = Lock()


def admin_only(x_admin_token: Annotated[str, Header()] = ""):
    """Anyone who can upload can put words in the city's mouth, so this is never open."""
    token = os.getenv("STEK_ADMIN_TOKEN", "")
    if not token:
        raise HTTPException(403, "Hochladen ist ausgeschaltet. Dafür STEK_ADMIN_TOKEN setzen.")
    if not secrets.compare_digest(x_admin_token.encode(), token.encode()):
        raise HTTPException(401, "Falsches Passwort.")


@app.get("/", include_in_schema=False)
def demo_page():
    return FileResponse(STATIC / "index.html", headers=FRESH)


@app.get("/hintergrund", include_in_schema=False)
def background():
    """The drawing of Heidelberg, or a photo if there is a heidelberg.jpg next to it."""
    photo = STATIC / "heidelberg.jpg"
    return FileResponse(photo if photo.exists() else STATIC / "heidelberg.svg")


@app.get("/verwalten", include_in_schema=False)
def admin_page():
    return FileResponse(STATIC / "verwalten.html", headers=FRESH)


@app.get("/health")
def health(retriever: Search):
    return {"status": "ok", "chunks_loaded": len(retriever.chunks), "ollama_model": OLLAMA_MODEL}


@app.get("/topics", response_model=list[Topic])
def topics(retriever: Search):
    return retriever.topics


@app.post("/chat", response_model=Answer)
def chat(req: ChatRequest, retriever: Search):
    german = german_version(req.message, req.language)
    if is_vague(german):
        return Answer(reply=language.VAGUE[req.language], sources=[], side="official")
    return answer(german, req.language, retriever, asks_for_opinions(german), k=req.top_k or 5, topic=req.topic)


@app.post("/compare", response_model=Comparison)
def compare(req: Question, retriever: Search):
    """Answer the same question twice, from city documents and from citizen input."""
    german = german_version(req.message, req.language)
    if is_vague(german):
        raise HTTPException(422, language.VAGUE[req.language])
    return Comparison(
        official=answer(for_the_city(german), req.language, retriever, citizens=False),
        citizens=answer(german, req.language, retriever, citizens=True),
    )


@app.get("/documents", response_model=list[Document])
def list_documents(retriever: Search):
    found = {}
    for chunk in retriever.chunks:
        document = found.setdefault(chunk["document_id"], {
            "id": chunk["document_id"], "title": chunk["document_title"], "published": chunk["publication_date"],
            "side": "citizens" if chunk["authority_level"] > 3 else "official",
            "url": chunk["source_url"], "added": chunk.get("added"), "chunks": 0,
        })
        document["chunks"] += 1
    return sorted(found.values(), key=lambda d: (d["added"] or "", d["published"]), reverse=True)


@app.post("/documents", response_model=Document, status_code=201, dependencies=[Depends(admin_only)])
def add_document(
    retriever: Search,
    file: Annotated[UploadFile, File()],
    title: Annotated[str, Form(min_length=3, max_length=200)],
    side: Annotated[Literal["official", "citizens"], Form()],
    published: Annotated[str, Form(pattern=r"^(\d{4}(-\d{2}){0,2})?$")] = "",
    url: Annotated[str, Form(pattern=r"^(https?://\S+)?$")] = "",
):
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Die Datei ist größer als 60 MB.")
    filename = re.sub(r"[^\w .()+-]", "_", file.filename or "dokument.pdf")
    with changing_documents:
        try:
            document_id = documents.add(data, filename, title.strip(), side, published, url, retriever.embed,
                                        [c["text"] for c in get_retriever().chunks], documents.ADDED)
        except documents.Rejected as error:
            raise HTTPException(422, str(error)) from error
        get_retriever.cache_clear()  # the next question loads the corpus again, takes about 2 seconds
    return next(d for d in list_documents(get_retriever()) if d["id"] == document_id)


@app.delete("/documents/{document_id}", status_code=204, dependencies=[Depends(admin_only)])
def remove_document(document_id: str):
    with changing_documents:
        if not documents.remove(document_id, documents.ADDED):
            raise HTTPException(404, "Nur später hinzugefügte Dokumente können gelöscht werden.")
        get_retriever.cache_clear()
