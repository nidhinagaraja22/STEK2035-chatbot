"""Checks an answer against its sources before anyone sees it.

Works on words, so it finds invented terms, wrong source numbers, sentences from
nowhere, wrong numbers and an added "nicht". It doesn't understand the text, so other ways of
twisting a statement still get through.
"""
import re

from backend.retrieval import tokenize

# With 0.5, 82 % of the sentences of a good model (qwen2.5:32b) pass, but only
# 2 % when they are compared with the sources of a different question.
MIN_SHARE = 0.5
MIN_REASON = 0.3  # "..., um den Verkehr zu reduzieren": models like to invent a purpose

SENTENCE_END = re.compile(r"(?<!\b\w\.)(?<!\d\.)(?<=[.!?\]])\s+(?=[A-ZÄÖÜ„])")
SOURCE_NUMBER = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")
FAKE_PARAGRAPH = re.compile(r"\s*\(§[^)]*\)")  # small models write "(§2 STEK 2035)" instead of [2]
NOT_FOUND = re.compile(r"\b(?:kein|nicht)\w*\b.*\b(?:Information|Angabe|Aussage|genannt|enthalten|erwähnt|[Aa]ntwort|hervor)"
                       r"|\b(?:enthalten|enthält|nennen|steht)\b.*\b(?:kein|nicht)", re.I)

NEGATION = re.compile(r"\b(?:nicht(?! nur)|nichts|nie|niemals|kein\w*|weder|ohne)\b", re.I)
LACK = re.compile(r"\b(?:fehl\w+|mangel\w*)\b", re.I)
PASSAGE = re.compile(r"(?<=[.!?])\s+|\s+(?=[-–•]\s)")  # sentences, list items and single comments
PURPOSE = re.compile(r",\s(?:um|damit|was|wodurch|sodass)\s[^,]+?(?=[.!?]?$)")

NUMBER = re.compile(r"(\d+(?:[.,]\d+)*)(?:\s*(%|Prozent\b|€|Euro\b))?")
UNIT = {"Prozent": "%", "€": "Euro"}
PLANNED_FOR = re.compile(r"\b(?:[Ff]ür|[Bb]is|Ende|Jahr) (20\d\d)\b")
PAST_TENSE = {"plant": "plante", "planen": "planten", "soll": "sollte", "sollen": "sollten"}
MANY = re.compile(r"(?<![Ww]ie )\b([Vv])iele([nr]?)\b(?= (?:Menschen|Leute|Personen|Bürger|Teilnehm|Befragte|"
                  r"wünschen|fordern|wollen|möchten|finden|kritisieren))")
LIST_NUMBER = re.compile(r"^\s*\d+\.\s+")


def numbers(text):
    """1.000 and 1000 are the same, 300 Euro and 300 members are not."""
    return {(number.replace(".", ""), UNIT.get(unit, unit)) for number, unit in NUMBER.findall(text)}


def wrong_numbers(text, known):
    values = {number for number, _ in known}
    return any((number, unit) not in known if unit else number not in values for number, unit in numbers(text))


def share(words, source):
    def found(word):
        # "Radweg" also counts if the source says "Radwegenetz"
        return word in source or len(word) > 5 and any(word in w or len(w) > 5 and w in word for w in source)
    return sum(map(found, words)) / len(words)


def invented_nouns(text, sources, vocabulary):
    """Nouns that appear nowhere in the whole corpus, like "Baukramb".

    Only nouns: a verb form can be missing by chance, and compounds are fine if
    one part is known.
    """
    nouns = tokenize(" ".join(re.findall(r"(?<=\s)[A-ZÄÖÜ][a-zäöüß]\w+", text)))
    known = set().union(*sources) | vocabulary | {"text", "auszug", "textauszug"}
    return [noun for noun in nouns if noun not in known and not any(len(w) > 6 and w in noun for w in known)]


def adds_negation(text, words, chunks):
    """True if the answer says "nicht" and the closest passage doesn't.

    gemma3:4b turned "es entsteht der Eindruck, das ist so gewollt" into "der
    Eindruck wird nicht geteilt". The other direction, a "nicht" that got lost, is
    not checked: it flagged 5 correct sentences and no wrong one in 60 answers.
    """
    if not NEGATION.search(text):
        return False
    passages = [p for c in chunks for p in PASSAGE.split(" ".join(c["text"].split())) if len(tokenize(p)) > 1]
    closest = max(passages, key=lambda p: share(words, set(tokenize(p))), default="")
    return not (NEGATION.search(closest) or LACK.search(closest))


def past_plans(reply, this_year):
    """Old press releases are still online, so "Die Stadt plant für 2024" becomes "plante"."""
    lines = []
    for line in reply.split("\n"):
        sentences = SENTENCE_END.split(line)
        for i, sentence in enumerate(sentences):
            years = [int(year) for year in PLANNED_FOR.findall(sentence)]
            if years and max(years) < this_year:
                sentences[i] = re.sub(r"\b(?:plant|planen|soll|sollen)\b", lambda verb: PAST_TENSE[verb[0]], sentence)
        lines.append(" ".join(sentences))
    return "\n".join(lines)


def some_not_many(reply, chunks):
    """A few comments are not "viele", unless the report itself says so."""
    if any(MANY.search(c["text"]) for c in chunks):
        return reply
    return MANY.sub(lambda m: ("Ei" if m[1] == "V" else "ei") + "nige" + m[2], reply)


def check(reply, chunks, vocabulary, question=""):
    """Return the answer without unsupported statements, and a list of what was removed."""
    sources = [set(tokenize(f"{c['document_title']} {c['text']}")) for c in chunks]
    paragraphs = " ".join(f"{c['document_title']} {c['text']}" for c in chunks)
    known_numbers = numbers(f"{paragraphs} {question}")
    lines, removed = [], []
    for line in reply.replace("**", "").split("\n"):
        if "§" not in paragraphs:
            line = FAKE_PARAGRAPH.sub("", line)
        line = LIST_NUMBER.sub("", line)
        kept = []
        for sentence in SENTENCE_END.split(line.strip()):
            text = SOURCE_NUMBER.sub("", sentence).strip()
            words = set(tokenize(text))
            if not words or NOT_FOUND.search(text):
                kept.append(text)
                continue
            shares = [share(words, source) for source in sources]
            purpose = PURPOSE.search(text)
            reason = set(tokenize(purpose[0])) if purpose else None
            if reason and max(shares) >= MIN_SHARE and share(reason, sources[shares.index(max(shares))]) < MIN_REASON:
                removed.append(purpose[0].strip(", "))
                text = text.replace(purpose[0], "")
                words = set(tokenize(text))
                shares = [share(words, source) for source in sources]
            if (max(shares) < MIN_SHARE or invented_nouns(text, sources, vocabulary)
                    or wrong_numbers(text, known_numbers) or adds_negation(text, words, chunks)):
                removed.append(sentence)
                continue
            named = [int(n) for group in SOURCE_NUMBER.findall(sentence) for n in group.split(",")]
            right = [n for n in named if 0 < n <= len(shares) and shares[n - 1] >= MIN_SHARE]
            number = "".join(f"[{n}]" for n in dict.fromkeys(right)) or f"[{shares.index(max(shares)) + 1}]"
            kept.append(re.sub(r"([.!?:]?)$", rf" {number}\1", text, count=1))
        lines.append(" ".join(kept))
    # a bullet or an introduction with nothing after it says nothing
    lines = [line for line in lines if re.search(r"\w", line)]
    while lines and lines[-1].endswith(":"):
        lines.pop()
    return "\n".join(lines), removed
