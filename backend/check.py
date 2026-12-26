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
POSSIBLE = re.compile(r"\b(?:kann|können|könnten?)\b")
DECIDED = re.compile(r"\b(?:soll|sollen|plant|planen|geplant|wird)\b")
NEARLY_LITERAL = 0.8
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
    here = set().union(*sources)
    known = here | vocabulary | {"text", "auszug", "textauszug"}

    def compound(noun):  # "Sommerhitze" is fine if the sources say "Hitze im Sommer"
        return any(noun.startswith(a) and noun.endswith(b) and len(a) + len(b) >= len(noun) - 2
                   for a in here for b in here if min(len(a), len(b)) > 3)

    return [noun for noun in nouns
            if noun not in known and not any(len(w) > 6 and w in noun for w in known) and not compound(noun)]


def closest_passage(words, chunks, neighbours=0):
    """The passage with the most common words, and how many of the words it has."""
    best, closest = 0, ""
    for comment in (line for chunk in chunks for line in chunk["text"].split("\n")):
        passages = PASSAGE.split(comment)
        for i, passage in enumerate(passages):
            score = share(words, set(tokenize(passage))) if words else 0
            if score > best:
                best, closest = score, " ".join(passages[max(i - neighbours, 0):i + neighbours + 1])
    return best, closest


def adds_negation(text, words, chunks):
    """True if the answer says "nicht", but not the closest passage or its neighbours in the same comment.

    gemma3:4b turned "es entsteht der Eindruck, das ist so gewollt" into "der
    Eindruck wird nicht geteilt". The other direction, a "nicht" that got lost, is
    not checked: it flagged 5 correct sentences and no wrong one in 60 answers.
    """
    if not NEGATION.search(text):
        return False
    _, closest = closest_passage(words, chunks, neighbours=1)
    return not (NEGATION.search(closest) or LACK.search(closest))


def possible_plans(reply, chunks):
    """ "Das Ufer kann umgebaut werden" is an idea, not a decision, so "soll" becomes "könnte"."""
    lines = []
    for line in reply.split("\n"):
        sentences = SENTENCE_END.split(line)
        for i, sentence in enumerate(sentences):
            score, closest = closest_passage(set(tokenize(SOURCE_NUMBER.sub("", sentence))), chunks)
            if score >= NEARLY_LITERAL and POSSIBLE.search(closest) and not DECIDED.search(closest):
                sentences[i] = re.sub(r"\bsoll(en)?\b", r"könnte\1", sentence).replace("könnteen", "könnten")
        lines.append(" ".join(sentences))
    return "\n".join(lines)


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
            if (max(shares) < MIN_SHARE or invented_nouns(text, [*sources, set(tokenize(question))], vocabulary)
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
