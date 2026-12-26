"""German and English. A small fake model stands in for Ollama."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import rag_server
from backend.language import language_of, rewrite_prompt, same_content
from backend.retrieval import Retriever

IN_GERMAN = {
    "How will cycling be expanded?": "Wie wird der Radverkehr ausgebaut?",
    "What do residents want for the old town?": "Was wünschen sich Bürger für die Altstadt?",
    "What is Heidelberg planning?": "Was plant Heidelberg?",
}


class FakeModel:
    """Translates a few questions and otherwise quotes the first source."""
    def __init__(self):
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if prompt.startswith("Übersetze die Frage"):
            return IN_GERMAN.get(prompt.rsplit("\n", 1)[1], "")
        if prompt.startswith("Translate"):
            return "This is the English version [1]."
        first_source = prompt.split("[1] ", 1)[1].split("\n\n", 1)[0].split(": ", 1)[1]
        return " ".join(first_source.split()[:12]) + " [1]."


@pytest.fixture(scope="module")
def retriever():
    r = Retriever(None)

    def embed(text):
        return np.array([embed(t) for t in text]) if isinstance(text, list) else r.vectors[np.argmax(r.keyword_scores(text))]

    r.embed = embed
    return r


@pytest.fixture
def ask(retriever, monkeypatch):
    rag_server.app.dependency_overrides[rag_server.get_retriever] = lambda: retriever
    client = TestClient(rag_server.app)

    def ask(message, language, model):
        monkeypatch.setattr(rag_server, "ask_ollama", model)
        return client.post("/chat", json={"message": message, "language": language}).json()

    yield ask
    rag_server.app.dependency_overrides.clear()


def test_english_question_finds_the_same_sources_as_the_german_one(ask):
    english = ask("How will cycling be expanded?", "en", FakeModel())
    german = ask("Wie wird der Radverkehr ausgebaut?", "de", FakeModel())
    assert [s["chunk_id"] for s in english["sources"]] == [s["chunk_id"] for s in german["sources"]]


def test_question_and_answer_can_have_different_languages(ask):
    assert ask("Wie wird der Radverkehr ausgebaut?", "en", FakeModel())["reply"].startswith("This is the English")
    assert not ask("How will cycling be expanded?", "de", FakeModel())["reply"].startswith("This is the English")


def test_only_the_checked_answer_is_translated(ask):
    class Inventing(FakeModel):
        def __call__(self, prompt):
            reply = super().__call__(prompt)
            return reply + " Der Bürgermeister verschenkt Pizza an Touristen." if prompt.startswith("Auszüge") else reply

    model = Inventing()
    answer = ask("How will cycling be expanded?", "en", model)
    assert answer["removed"] == ["Der Bürgermeister verschenkt Pizza an Touristen."]
    assert "Pizza" not in model.prompts[-1]
    assert model.prompts[-1] == rewrite_prompt(answer["original"], "en")


def test_german_question_needs_no_extra_model_call(ask):
    model = FakeModel()
    ask("Wie wird der Radverkehr ausgebaut?", "de", model)
    assert len(model.prompts) == 1


def test_english_questions_follow_the_same_rules(ask):
    assert ask("What do residents want for the old town?", "en", FakeModel())["side"] == "citizens"
    assert ask("What is Heidelberg planning?", "en", FakeModel())["reply"].startswith("That is quite general")


def test_failed_translation_keeps_the_question(ask):
    assert ask("How many new flats are there?", "en", FakeModel())["sources"]


@pytest.mark.parametrize("text, language", [
    ("Wie soll sich der Radverkehr entwickeln?", "de"),
    ("What are the plans for cycling?", "en"),
    ("Radwege", None),
    ("The Stadtentwicklungskonzept is the plan of the city for Bahnstadt and Patrick-Henry-Village.", "en"),
])
def test_language_of(text, language):
    assert language_of(text) == language


def test_planning_terms_are_replaced_before_translating():
    text = "Die Förderung des Umweltverbundes hat Priorität [3]."
    assert "Förderung von walking, cycling and public transport hat" in rewrite_prompt(text, "en")
    assert text in rewrite_prompt(text, "einfach")


@pytest.mark.parametrize("english, fine", [
    ("Space for 5,000 jobs is planned [1].", True),
    ("Space for 5,000 jobs is planned.", False),
    ("Space for 500 jobs is planned [1].", False),
    ("Space for 5,000 jobs 正在规划 [1].", False),
    ("Space for 5,000 jobs is planned [1].\n\n(Note: I translated the text.)", False),
])
def test_bad_translations_are_noticed(english, fine):
    assert same_content("Platz für 5.000 Arbeitsplätze ist geplant [1].", english, "en") == fine


def test_bad_translation_is_repeated_sentence_by_sentence(monkeypatch):
    def model(prompt):
        text = prompt.rsplit("\n\n", 1)[1]
        return {"Erster Satz [1].": "First sentence [1].", "Zweiter Satz [2].": "第二 [2]."}.get(text, "First 第二 [1][2].")

    monkeypatch.setattr(rag_server, "ask_ollama", model)
    assert rag_server.rewrite("Erster Satz [1]. Zweiter Satz [2].", "en") == "First sentence [1]. Zweiter Satz [2]."
