"""The bad sentences are real answers of qwen2.5:3b and gemma3:4b."""
import pytest

from backend.check import check, past_plans, possible_plans, some_not_many
from backend.retrieval import Retriever, tokenize

CHUNKS = [
    {"document_title": "Stadtentwicklungskonzept 2035", "text":
        "Die Stadt baut einen Bodenfonds auf, um Bauland zu kaufen und bezahlbaren Wohnraum zu schaffen. "
        "Leerstand soll verringert werden."},
    {"document_title": "Statusbericht", "text": "Das Radwegenetz wird ausgebaut und Lücken werden geschlossen."},
]


@pytest.fixture(scope="module")
def vocabulary():
    return Retriever(None).vocabulary


def test_supported_sentence_stays_and_gets_its_source(vocabulary):
    assert check("Lücken im Radwegenetz werden geschlossen.", CHUNKS, vocabulary) == \
        ("Lücken im Radwegenetz werden geschlossen [2].", [])


def test_wrong_source_number_is_corrected(vocabulary):
    text, _ = check("Lücken im Radwegenetz werden geschlossen [1]. Die Stadt baut einen Bodenfonds auf [7].", CHUNKS, vocabulary)
    assert text == "Lücken im Radwegenetz werden geschlossen [2]. Die Stadt baut einen Bodenfonds auf [1]."


@pytest.mark.parametrize("sentence", [
    "Ein System der Quoten auf Phönixe sollten auch so bezeichnet werden.",
    "Die Stadt will bezahlbaren Wohnraum schaffen und den Baukrambs finanzieren.",
    "Der Baukrambs wird gebaut.",
    "Die Stadt baut kommunale Bodenschätze auf, um Bauland zu kaufen.",
    "Sozialer Konflikt mit Bewohnern muss mit flexiblen Arbeitszeiten gelöst werden (§2 STEK 2035).",
])
def test_invented_sentences_are_removed(sentence, vocabulary):
    text, removed = check(sentence, CHUNKS, vocabulary)
    assert text == "" and len(removed) == 1


def test_saying_that_nothing_was_found_is_allowed(vocabulary):
    text = "Die Auszüge enthalten keine Angaben zum Gehalt des Oberbürgermeisters."
    assert check(text, CHUNKS, vocabulary) == (text, [])


def test_compounds_and_new_word_forms_are_not_invented(vocabulary):
    text, removed = check("Die Stadt kauft Bauland, damit bezahlbarer Wohnraum entsteht.", CHUNKS, vocabulary)
    assert not removed
    assert tokenize(text)


COMMENTS = [{"document_title": "Online-Beteiligung 2024", "text":
    "• - Fazit dieser Planung: Wohnraumdefizit für 30.750 Menschen. - Somit entsteht der Eindruck die Wohnraumknappheit "
    "ist von den Stadtplanern so gewollt.\n• Keine Reihenhäuser in der Bahnstadt.\n• In den Stadtteilen fehlen Räume für Musik.\n"
    "• Die Kultur ist sehr stark. Ich sehe keinen Bedarf nach weiterer Stärkung. Investitionen in anderen Bereichen sind wichtiger."}]


@pytest.mark.parametrize("sentence, removed", [
    ("Der Eindruck einer Wohnraumknappheit durch die Stadtplaner wird nicht geteilt.", 1),
    ("Es entsteht der Eindruck, dass die Wohnraumknappheit von den Stadtplanern gewollt ist.", 0),
    ("Einige wünschen sich keine Reihenhäuser in der Bahnstadt.", 0),
    ("Räume für Musik sind in den Stadtteilen nicht vorhanden.", 0),
    ("Die Kultur ist stark und braucht nicht mehr Investitionen, andere Bereiche sind wichtiger.", 0),
])
def test_added_negation_is_removed(sentence, removed, vocabulary):
    assert len(check(sentence, COMMENTS, vocabulary)[1]) == removed


@pytest.mark.parametrize("sentence, removed", [
    ("Es gibt ein Wohnraumdefizit für 30.750 Menschen.", 0),
    ("Es gibt ein Wohnraumdefizit für 37.050 Menschen.", 1),
])
def test_wrong_numbers_are_removed(sentence, removed, vocabulary):
    assert len(check(sentence, COMMENTS, vocabulary)[1]) == removed


def test_numbers_from_lists_and_from_the_question_are_fine(vocabulary):
    text = "1. Es gibt ein Wohnraumdefizit für 30.750 Menschen.\n2. Bis 2035 fehlen Räume für Musik in den Stadtteilen."
    assert len(check(text, COMMENTS, vocabulary)[1]) == 1
    assert check(text, COMMENTS, vocabulary, "Was fehlt bis 2035?")[1] == []


@pytest.mark.parametrize("before, after", [
    ("Die Stadt plant für 2024 einen Radweg [1].", "Die Stadt plante für 2024 einen Radweg [1]."),
    ("Bis 2024 sollen Wege entstehen [1].", "Bis 2024 sollten Wege entstehen [1]."),
    ("Die Stadt plant bis 2035 mehr Grün [1].", "Die Stadt plant bis 2035 mehr Grün [1]."),
    ("Laut Bericht 2023 plant die Stadt mehr Grün [1].", "Laut Bericht 2023 plant die Stadt mehr Grün [1]."),
])
def test_plans_for_past_years(before, after):
    assert past_plans(f"Erste Zeile [1].\n{before}", 2026) == f"Erste Zeile [1].\n{after}"


def test_a_few_comments_are_not_many():
    reply = "Viele Menschen wünschen sich weniger Autos [1]."
    assert some_not_many(reply, [{"text": "OB weniger Autos OB"}]) == "Einige Menschen wünschen sich weniger Autos [1]."
    assert some_not_many(reply, [{"text": "Viele Teilnehmende wünschen sich weniger Autos."}]) == reply


def test_same_number_with_another_unit_is_wrong(vocabulary):
    source = [{"document_title": "Bericht", "text": "Kulturausgaben: Zielwert 2035 über 300 Mitgliedschaften je 1.000 Einwohner"}]
    assert check("Die Kulturausgaben sollen 2035 über 300 Euro je Einwohner liegen [1].", source, vocabulary)[0] == ""
    assert check("Zielwert 2035 sind über 300 Mitgliedschaften je 1000 Einwohner [1].", source, vocabulary)[1] == []


def test_invented_purpose_is_cut_off(vocabulary):
    source = [{"document_title": "Freie Gehwege", "text": "Stadt plant Verbesserung des Rad- und Schulwegs in der Altstadt"}]
    text, removed = check("Die Stadt plant einen besseren Schulweg in der Altstadt, um den Autoverkehr zu reduzieren [1].",
                          source, vocabulary)
    assert text == "Die Stadt plant einen besseren Schulweg in der Altstadt [1]."
    assert removed == ["um den Autoverkehr zu reduzieren"]


def test_compound_of_words_from_the_sources_is_not_invented(vocabulary):
    source = [{"document_title": "STEK", "text": "Gezielte Informationskampagnen und Warnungen helfen bei Hitze im Sommer"}]
    assert check("Informationskampagnen und Warnungen helfen bei Sommerhitze [1].", source, vocabulary)[1] == []


def test_an_idea_is_not_a_plan():
    source = [{"text": "Innenstadt und Neckarufer können besser vernetzt, das Ufer als Promenade umgebaut werden."}]
    assert possible_plans("Das Ufer soll als Promenade umgebaut werden [1].", source) == \
        "Das Ufer könnte als Promenade umgebaut werden [1]."
    decided = [{"text": "Das Ufer soll als Promenade umgebaut werden."}]
    assert possible_plans("Das Ufer soll als Promenade umgebaut werden [1].", decided) == \
        "Das Ufer soll als Promenade umgebaut werden [1]."
