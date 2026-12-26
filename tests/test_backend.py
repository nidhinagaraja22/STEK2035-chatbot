"""Checks the parts that broke before. Runs without the embedding model and without Ollama."""
import re
from datetime import date

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import rag_server
from backend.retrieval import Retriever, asks_for_opinions, clean, for_the_city, is_vague, without_plan_name


@pytest.fixture(scope="module")
def retriever():
    r = Retriever(embed=None)
    by_text = {}

    # Stand-in for the model: use the stored vector of the best keyword match.
    def embed(text):
        if isinstance(text, list):
            return np.array([embed(t) for t in text])
        if text not in by_text:
            by_text[text] = r.vectors[np.argmax(r.keyword_scores(text.removeprefix("query: ")))]
        return by_text[text]

    r.embed = embed
    return r


@pytest.fixture
def client(retriever, monkeypatch):
    monkeypatch.setattr(rag_server, "ask_ollama", lambda prompt: "Antwort [1]")
    rag_server.app.dependency_overrides[rag_server.get_retriever] = lambda: retriever
    yield TestClient(rag_server.app)
    rag_server.app.dependency_overrides.clear()


def test_every_topic_can_be_searched(client):
    topics = client.get("/topics").json()
    assert topics
    for topic in topics:
        response = client.post("/chat", json={"message": "Wie viele Wohnungen werden gebaut?", "topic": topic["id"]})
        assert response.status_code == 200
        assert response.json()["sources"]


def test_policy_question_gets_no_citizen_sources(client):
    sources = client.post("/chat", json={"message": "Wie wird der Radverkehr ausgebaut?"}).json()["sources"]
    assert len(sources) == 5
    assert all(s["authority_level"] <= 3 for s in sources)


def test_compare_keeps_both_sides_apart(client):
    data = client.post("/compare", json={"message": "Was passiert mit dem Autoverkehr?"}).json()
    assert all(s["authority_level"] <= 3 for s in data["official"]["sources"])
    assert all(s["authority_level"] >= 4 for s in data["citizens"]["sources"])


def test_public_event_counts_as_citizen_input(retriever):
    # The Zukunftsreise was an event with 400 citizens but used to be labelled as official.
    assert {c["authority_level"] for c in retriever.chunks if c["document_id"] == "zukunftsreise_2035"} == {4}


def test_question_about_the_plan_uses_the_plan(retriever):
    hits = retriever.search("Wie viele Kilometer Fernwärmeleitung müssen laut STEK 2035 neu verlegt werden?")
    assert any("100 Kilometer Fernwärmeleitung" in " ".join(h["text"].split()) for h in hits)
    assert sum(h["authority_level"] == 1 for h in hits) >= 2


def test_replaced_plan_is_only_used_for_questions_about_the_past(retriever):
    def documents(question):
        return {h["document_id"] for h in retriever.search(question, k=10)}

    assert "stadtentwicklungsplan_2015" not in documents("Wie soll preiswertes Wohnen mit einem kommunalen Bodenfonds entstehen?")
    assert "stadtentwicklungsplan_2015" in documents("Was stand 2015 zum preiswerten Wohnen und zum Bodenfonds im Plan?")


def test_charts_without_labels_are_not_used(retriever):
    hits = retriever.search("Wie gern fahren die Befragten Auto, Fahrrad und ÖPNV laut Mobilitätsbefragung SrV 2023?", k=10)
    assert not any("44 % 36 % 38 %" in " ".join(h["text"].split()) for h in hits)


@pytest.mark.parametrize("question, for_city", [
    ("Was sagen die Bürger zu Autos in der Altstadt?", "Was plant die Stadt zu Autos in der Altstadt?"),
    ("Was denken die Leute über Radwege?", "Was plant die Stadt zu Radwege?"),
    ("Wie wurden Bürgerinnen und Bürger am STEK 2035 beteiligt?", None),
    ("Wie wird die Stadt klimaneutral?", None),
])
def test_city_column_searches_for_plans(question, for_city):
    assert for_the_city(question) == (for_city or question)


def test_no_duplicates_and_few_web_pages(retriever):
    for question in ("Welche Ziele hat das STEK 2035?", "Was tut die Stadt für Umwelt und Natur?"):
        hits = retriever.search(question)
        assert len({" ".join(h["text"].split()) for h in hits}) == len(hits)
        assert sum(h["document_id"] == "website_html" for h in hits) <= 2


def test_document_sources_have_pages(retriever):
    documents = [c for c in retriever.chunks if c["source"] == "document"]
    assert sum(c["page"] is not None for c in documents) > 0.99 * len(documents)


@pytest.mark.parametrize("question, vague", [
    ("Was plant Heidelberg?", True),
    ("Erzähl mir was.", True),
    ("Was ist das STEK 2035?", False),
    ("Bis wann will Heidelberg klimaneutral sein?", False),
])
def test_vague_questions(question, vague):
    assert is_vague(question) == vague


@pytest.mark.parametrize("question, opinions", [
    ("Was wünschen sich junge Menschen in der Altstadt?", True),
    ("Welche Kritik haben Anwohner?", True),
    ("Wie will die Stadt Bürger beteiligen?", False),
    ("Was sagt das STEK über Menschen mit Behinderung?", False),
])
def test_opinion_questions(question, opinions):
    assert asks_for_opinions(question) == opinions


def test_plan_name_is_removed_only_if_something_is_left():
    assert without_plan_name("Was sind Kulturangebote laut STEK 2035?") == "Was sind Kulturangebote ?"
    assert without_plan_name("Was ist das STEK 2035?") == "Was ist das STEK 2035?"


def test_no_keyword_match_leaves_ranking_to_the_embeddings(retriever):
    everything = np.arange(len(retriever.chunks))
    similarity = retriever.vectors @ retriever.vectors[100]
    ranked = retriever.rank(similarity, np.zeros(len(everything)), everything)
    assert ranked[0] == 100


def test_bad_input_and_missing_model(client, monkeypatch):
    assert client.post("/chat", json={"message": "Radwege", "top_k": -1}).status_code == 422
    assert client.post("/compare", json={"message": "Was plant Heidelberg?"}).status_code == 422
    monkeypatch.undo()
    monkeypatch.setattr(rag_server, "OLLAMA_URL", "http://127.0.0.1:9")
    assert client.post("/chat", json={"message": "Radwege"}).status_code == 503


def test_pages_and_background(client):
    for path, kind in (("/", "text/html"), ("/verwalten", "text/html"), ("/hintergrund", "image/")):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(kind)


def test_browser_asks_for_the_current_page(client):
    assert client.get("/").headers["cache-control"] == "no-cache"


def test_city_prompt_knows_the_year(client, monkeypatch):
    prompts = []
    monkeypatch.setattr(rag_server, "ask_ollama", lambda prompt: prompts.append(prompt) or "Antwort [1]")
    client.post("/compare", json={"message": "Was plant die Stadt für Autos in der Altstadt?"})
    assert any(f"Wir haben das Jahr {date.today().year}" in prompt for prompt in prompts)


def test_single_opinions_are_marked_for_the_model(retriever):
    opinion = next(c for c in retriever.chunks if c["authority_level"] == 5)
    report = next(c for c in retriever.chunks if c["authority_level"] == 4)
    assert "Einzelmeinung" in rag_server.source_name(opinion)
    assert "Einzelmeinung" not in rag_server.source_name(report)


def test_page_works_behind_a_proxy(client):
    """On the Data Lab the page is at /user/<name>/proxy/8000/, so links must not start with a slash."""
    for path in ("/", "/verwalten"):
        assert not re.search(r"""(?:fetch\(|url\()["'`]?/""", client.get(path).text)


def test_pdf_leftovers_are_cleaned():
    assert clean("Zielwert über 300 Mit\xad gliedschaften, Straßen -\nbahn, Umweltverbund G.") == \
        "Zielwert über 300 Mitgliedschaften, Straßenbahn, Umweltverbund."
    assert clean("Rad-\nund Fußwege") == "Rad- und Fußwege"
    assert clean("Kulturausgaben 0 50 100 150 200 2019 2020 je Einwohner") == "Kulturausgaben je Einwohner"
    assert clean("mehr Bäume \nOB \nWeniger Autos \nOB") == "• mehr Bäume\n• Weniger Autos"


def test_strategy_comes_first_and_old_brochures_are_out(retriever):
    results = retriever.search("Wie soll bezahlbarer Wohnraum entstehen?")
    levels = [r["authority_level"] for r in results]
    assert levels == sorted(levels)
    assert not any("Neubürger" in r["document_title"] for r in results)


def test_every_comment_is_a_source_of_its_own(retriever):
    chunks = retriever.search("Was sagen Bürger über Autos in der Altstadt?", citizens=True)
    comments = retriever.single_comments(chunks, "Was sagen Bürger über Autos in der Altstadt?")
    assert len(comments) <= 8
    assert not any("•" in c["text"] for c in comments)
    assert len({c["text"] for c in comments}) == len(comments)
