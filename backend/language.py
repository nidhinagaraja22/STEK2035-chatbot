"""Everything that depends on the language of the question or the answer."""
import re

VAGUE = {
    "de": "Das ist sehr allgemein. Zu welchem Thema möchten Sie etwas wissen, "
          "zum Beispiel Wohnen, Verkehr, Klima oder Kultur?",
    "einfach": "Ihre Frage ist sehr allgemein. Nennen Sie bitte ein Thema. "
               "Zum Beispiel: Wohnen, Verkehr oder Klima.",
    "en": "That is quite general. Which topic are you interested in, "
          "for example housing, transport, climate or culture?",
}
NOTHING_FOUND = {
    "de": "Dazu gibt es in den Dokumenten nichts.",
    "einfach": "Dazu steht nichts in den Texten.",
    "en": "The documents say nothing about this.",
}
UNCLEAR = {
    "de": "Darauf geben die Quellen keine klare Antwort. Die passendsten Textstellen stehen unten.",
    "einfach": "Die Texte geben keine klare Antwort. Unten stehen die Textstellen.",
    "en": "The sources give no clear answer to this. The closest passages are listed below.",
}

TO_GERMAN = """Übersetze die Frage ins Deutsche. Wenn sie schon deutsch ist, gib sie unverändert zurück.
Beantworte sie nicht. Schreib nur die Frage.

{text}"""
# gemma3:4b ignores a word list in the prompt, so these are replaced before it translates.
TERMS = {
    r"\bdes Umweltverbund(?:e?s)?\b": "von walking, cycling and public transport",
    r"\b(?:(?:der|dem|den) )?Umweltverbund\b": "walking, cycling and public transport",
    r"\bÖPNV\b": "public transport",
    r"\bEine Person meint\b": "Eine Person sagt",  # became "One person means"
    r"\bdes ruhenden Verkehrs\b": "von parked cars",
    r"\bAufenthaltsqualität\b": "appeal as a place to spend time",
    r"\bMIV\b": "car traffic",
}
# The answer is always written and checked in German first, because the sources are German.
REWRITE = {
    "en": """Translate the text into English.
Keep every number like [2] where it is. Copy figures exactly: "liegt mit 56 Prozent niedriger" is "is lower, at 56 percent".
Keep German names of places and programmes. Add nothing.
Write only the translation.

{text}""",
    "einfach": """Schreib den Text in Einfacher Sprache um: kurze Sätze, einfache Wörter.
Lass Nummern wie [2] stehen. Füge nichts hinzu. Schreib nur den neuen Text.

{text}""",
}

# Common words that exist in only one of the two languages, so no "was", "die" or "will".
GERMAN = set("der das und ist nicht für mit wird werden den dem ein eine wie welche soll sich zu im "
             "auf von wer warum wann gibt es sind auch oder".split())
ENGLISH = set("the what how does do are which why when where who and of to is for with there be has "
              "have should about people".split())


def language_of(text):
    """"de", "en" or None if there is nothing to go by, for example in "Radwege"."""
    words = re.findall(r"\w+", text.lower())
    german, english = sum(w in GERMAN for w in words), sum(w in ENGLISH for w in words)
    if german == english:
        return None
    return "de" if german > english else "en"


def same_content(german, rewritten, wanted):
    """False if figures or sources changed, or if the model did something else than translate.

    qwen2.5:32b switched to Chinese in the middle of an answer and added a note.
    """
    def figures(text):
        return set(re.findall(r"\d+", re.sub(r"(?<=\d)[.,](?=\d)", "", text)))

    other_script = re.search(r"[^\x00-\u024f\u2000-\u20ff]", rewritten)
    added_lines = wanted == "en" and "\n" in rewritten and "\n" not in german
    return bool(rewritten) and figures(german) == figures(rewritten) and not other_script and not added_lines


def rewrite_prompt(text, wanted):
    if wanted == "en":
        for german, english in TERMS.items():
            text = re.sub(german, english, text)
    return REWRITE[wanted].format(text=text)
