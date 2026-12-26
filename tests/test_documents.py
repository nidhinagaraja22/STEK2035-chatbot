"""Adding documents while the server runs. Uses small PDFs made on the fly."""
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend import documents, rag_server
from backend.retrieval import Retriever
from scripts.check_website import PdfLinks, describe

TOKEN = {"X-Admin-Token": "geheim"}
TEXT = ("Die Seilbahn zwischen Handschuhsheim und Rohrbach soll ab 2031 fahren. "
        "Der Gemeinderat hat dafür 84 Millionen Euro bewilligt. "
        "Eine Fahrt dauert neun Minuten und kostet so viel wie ein Busticket. ")


def make_pdf(*pages):
    pdf = pymupdf.open()
    for text in pages:
        space_left = pdf.new_page().insert_textbox(pymupdf.Rect(40, 40, 560, 810), text, fontsize=9)
        assert space_left >= 0, "text doesn't fit on the page"
    return pdf.tobytes()


@pytest.fixture(scope="module")
def embed():
    base = Retriever(None, added=documents.Path("does-not-exist"))

    def vector(text):
        if "Seilbahn" in text:  # a real model also puts question and passage close together
            return np.eye(768, dtype="float32")[0]
        return base.vectors[np.argmax(base.keyword_scores(text.split(": ", 1)[1]))]

    return lambda text: vector(text) if isinstance(text, str) else np.array([vector(t) for t in text])


@pytest.fixture
def client(embed, monkeypatch, tmp_path):
    monkeypatch.setenv("STEK_ADMIN_TOKEN", "geheim")
    monkeypatch.setattr(documents, "ADDED", tmp_path)
    monkeypatch.setattr(rag_server, "get_embedder", lambda: embed)
    monkeypatch.setattr(rag_server, "ask_ollama", lambda prompt: prompt)
    rag_server.get_retriever.cache_clear()
    yield TestClient(rag_server.app)
    rag_server.get_retriever.cache_clear()


def upload(client, data, headers=TOKEN, **fields):
    form = {"title": "Bericht Seilbahn", "side": "official", "published": "2026"} | fields
    return client.post("/documents", headers=headers, data=form, files={"file": ("seilbahn.pdf", data)})


def ask(client, question="Wann fährt die Seilbahn nach Rohrbach?"):
    data = client.post("/compare", json={"message": question}).json()
    return [{s["title"] for s in data[side]["sources"]} for side in ("official", "citizens")]


def test_new_document_is_used_right_away_and_can_be_removed(client):
    assert "Bericht Seilbahn" not in ask(client)[0]
    response = upload(client, make_pdf("Inhalt. " * 40, TEXT * 3))
    assert response.status_code == 201
    source = next(s for s in client.post("/chat", json={"message": "Wann fährt die Seilbahn?"}).json()["sources"]
                  if s["title"] == "Bericht Seilbahn")
    assert source["page"] == 2
    assert client.get("/documents").json()[0]["title"] == "Bericht Seilbahn"

    assert client.delete(f"/documents/{response.json()['id']}", headers=TOKEN).status_code == 204
    assert "Bericht Seilbahn" not in ask(client)[0]


def test_citizen_document_stays_on_the_citizen_side(client):
    upload(client, make_pdf(TEXT * 3), side="citizens")
    official, citizens = ask(client)
    assert "Bericht Seilbahn" in citizens
    assert "Bericht Seilbahn" not in official


def test_topic_filter_includes_new_documents(client):
    upload(client, make_pdf(TEXT * 3))
    hits = [client.post("/chat", json={"message": "Wann fährt die Seilbahn?", "topic": t["id"]}).json()["sources"]
            for t in client.get("/topics").json()]
    assert any(s["title"] == "Bericht Seilbahn" for sources in hits for s in sources)


def test_upload_needs_the_token(client, monkeypatch):
    assert upload(client, make_pdf(TEXT * 3), headers={}).status_code == 401
    assert client.delete("/documents/x", headers={"X-Admin-Token": "falsch"}).status_code == 401
    monkeypatch.delenv("STEK_ADMIN_TOKEN")
    assert upload(client, make_pdf(TEXT * 3)).status_code == 403


def test_rejected_files(client):
    assert upload(client, b"kein pdf").status_code == 422
    assert upload(client, make_pdf("", "")).status_code == 422
    assert upload(client, make_pdf(TEXT * 3), url="javascript:alert(1)").status_code == 422
    known = " ".join(" ".join(c["text"].split()) for c in rag_server.get_retriever().chunks[1900:1903])
    assert "schon enthalten" in upload(client, make_pdf(known)).json()["detail"]
    assert client.delete("/documents/stek_a3_strategy", headers=TOKEN).status_code == 404


def test_headers_and_footers_are_removed():
    topics = ["Wohnen", "Verkehr", "Klima", "Kultur", "Bildung", "Wirtschaft"]
    pages = documents.read_pages(make_pdf(*[
        f"STADT HEIDELBERG\nSeite {n} von 6\nHier geht es nur um das Thema {topic}." for n, topic in enumerate(topics, 1)]))
    assert pages == [f"Hier geht es nur um das Thema {topic}." for topic in topics]


def test_long_lists_are_split():
    chunks = documents.split(["wort " * 1000])
    assert max(len(text.split()) for text, _ in chunks) <= documents.CHUNK_WORDS


def test_links_from_the_city_website():
    parser = PdfLinks()
    parser.feed('<p><a href="/a/AK%20STEK_3.pdf"><span>Dokumentation STEK 2035: 3. Sitzung AK STEK 02.04.2025</span> (8,3 MB)</a>'
                '<a href="/a/12_pdf_STEK_Nachhaltigkeitsbericht_2026.pdf">Mehr dazu</a><a href="/b.html">Nein</a></p>'
                '<h2>Nachhaltigkeitsbericht 2026</h2><p><a href="/a/61_Nachhaltigkeitsbericht.pdf">Mehr dazu</a> (13,3 MB)</p>')
    assert [describe(*link) for link in parser.links] == [
        ("Dokumentation STEK 2035: 3. Sitzung AK STEK 02.04.2025", "2025-04-02"),
        ("STEK Nachhaltigkeitsbericht 2026", "2026"),
        ("Nachhaltigkeitsbericht 2026", "2026"),
    ]
