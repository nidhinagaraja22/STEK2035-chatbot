"""Search over the STEK corpus.

Combines embedding search with BM25 and keeps official documents and citizen
statements apart, so an opinion never ends up in an answer about city policy.
"""
import csv
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import snowballstemmer
from rank_bm25 import BM25Okapi

from backend import documents

CORPUS = Path("corpus/corpus_v2")
REGISTRY = Path("corpus/document_registry.csv")

# authority_level in the corpus: 1 STEK strategy, 2 city reports, 3 background,
# 4 workshop and participation reports, 5 single citizen comments
LAST_OFFICIAL_LEVEL = 3

POOL = 50            # candidates taken from each ranking before merging
RRF_K = 20           # 60 is common, but then the best keyword hit loses to chunks that are mediocre in both
KEYWORD_WEIGHT = 0.5  # with 1 the keywords push out good embedding results
WEB_WEIGHT = 0.8     # web pages have no date and are sometimes out of date
CHART_SHARE = 0.35   # more numbers than this and it is a chart that lost its labels
MAX_WEB_CHUNKS = 2   # web pages repeat the same intro text and push out the reports
MIN_PLAN_CHUNKS = 2  # if someone asks what the STEK says, the STEK has to be in the context
# Older than the STEK and only used for questions about the past. The brochures for new residents have no
# date and still say 800 new homes a year (STEK: 600) and 15,000 people in Patrick-Henry-Village (STEK: 10,000).
REPLACED = {"stadtentwicklungsplan_2015", "web_pdf_neubuerger_de", "web_pdf_neubuerger_en"}

STOPWORDS = set("""
aber alle als am an auch auf aus bei beim bis da das dass dem den der des die diese dieser
durch ein eine einem einen einer eines er es etwas für gegen geplant gibt haben hat ich ihr im in ist
kann keine können man mehr mich mir mit muss müssen nach nicht noch nur oder ohne sein seine
sich sie sind so soll sollen über um und uns unter vom von vor war waren was welche welchem
welchen welcher welches wenn wer werden wie will wir wird wo wurde wurden zu zum zur zwischen
""".split())

# words that are fine in a question but don't say what it is about
GENERIC = set("""
heidelberg heidelbergs heidelberger stadt stek 2035 stadtentwicklungskonzept plant planen sagt
sagen steht erzähl erzählen erfahren möchte wissen neues infos information informationen
""".split())

BROKEN_WORD = re.compile(r"(?<=[a-zäöüß])(?:\xad\s*| ?-\s*\n\s*)(?=[a-zäöüß])(?!(?:und|oder|bzw|sowie)\b)")
GLOSSARY_MARK = re.compile(r"(?<=[a-zäöüß])G\b|\sG(?=[\s.,;:)]|$)")  # "Umweltverbund G", explained in the appendix
CHART_NUMBERS = re.compile(r"(?:(?<=\s)|^)(?:(?:[\d.,%–+-]*\d[\d.,%–+-]*|[%<>=–-]+)\s+){5,}")
COMMENT_END = re.compile(r"(?:^|\s)OB\s*(?:\n|$)")  # after every comment in the online participation report
FOOTER = re.compile(r"(?:SEITE \d+ VON \d+ )?(?:DOKUMENTATION (?:(?!SEITE).){0,150}?)?ERSTELLT DURCH KOKONSULT"
                    r"(?: GMBH & CO\.(?: KG)?)?(?: IM AUFTRAG DER STADT HEIDELBERG)?(?: \d\d\.\d\d\.\d{4})?"
                    r"|^KG IM AUFTRAG DER STADT HEIDELBERG")

PLAN_NAME = re.compile(r"\b(?:(?:laut|im|des|das|vom|am|zum)\s+)?STEK\b(?:[ -]2035)?-?", re.I)
WHAT_IS_STEK = re.compile(r"^was (?:ist|bedeutet|heißt) (?:eigentlich )?(?:das |ein )?"
                          r"(?:stek|stadtentwicklungskonzept)\b", re.I)
PEOPLE = r"(?:bürger|einwohner|anwohner|bewohner|teilnehm|menschen|leute|jugendliche)\w*"
OPINION = (r"(?:wünsch|forder|meinung|mein(?:en|t)\b|denk|sag|kritisier|kritik|find|wollen|stör|"
           r"beteiligt|vorschl|vorgeschl)\w*")
# "was wünschen sich Bürger" and "wie wurden Bürger beteiligt", but not
# "was sagt das STEK über Menschen mit Behinderung"
ASKS_PEOPLE = re.compile(rf"\b{OPINION}(?:\s+\w+){{0,2}}\s+{PEOPLE}|"
                         rf"\b{PEOPLE}(?:\s+\w+){{0,3}}\s+{OPINION}", re.I)
EVENT = re.compile(r"\b(?:workshop|online-?beteiligung|zukunftsreise|arbeitstreffen)", re.I)

PAST = re.compile(r"\b(?:19\d\d|20[01]\d|früher|bisher|damals|seit|vergangen\w*|entwickelt|verändert|"
                  r"stadtentwicklungsplan\w*)\b", re.I)

stem = lru_cache(maxsize=None)(snowballstemmer.stemmer("german").stemWord)


def tokenize(text):
    return [stem(w) for w in re.findall(r"\w+", text.lower()) if len(w) > 2 and w not in STOPWORDS]


def clean(text):
    """Repair what the PDF export broke and put every comment on its own line."""
    text = BROKEN_WORD.sub("", text.replace("\ufffd", "")).replace("\xad", "")  # \ufffd: characters the export couldn't read
    text = CHART_NUMBERS.sub(" ", GLOSSARY_MARK.sub("", text))
    comments = [" ".join(FOOTER.sub(" ", " ".join(c.split())).split()) for c in COMMENT_END.split(text)]
    comments = [c for c in comments if c]
    return "\n".join(f"• {c}" for c in comments) if len(comments) > 1 else "".join(comments)


def without_plan_name(question):
    """Drop "laut STEK 2035" and similar before searching.

    Every web page about the plan contains the name, so with it in the query the
    results are mostly "Was ist das STEK?" pages.
    """
    shorter = re.sub(r"\s+", " ", PLAN_NAME.sub(" ", question)).strip()
    return shorter if tokenize(shorter) else question


def is_vague(question):
    if WHAT_IS_STEK.search(question):
        return False
    words = re.findall(r"\w+", question.lower())
    return not any(len(w) > 2 and w not in STOPWORDS and w not in GENERIC for w in words)


def asks_for_opinions(question):
    return bool(ASKS_PEOPLE.search(question) or EVENT.search(question))


def for_the_city(question):
    """ "Was sagen Bürger zu Autos?" finds surveys, but the city column should show plans."""
    match = ASKS_PEOPLE.search(question)
    if not match or not re.match(OPINION, match[0], re.I):
        return question
    topic = re.sub(r"^\s*(?:über|von)\b", "zu", question[match.end():]).strip(" ?.")
    return f"Was plant die Stadt {topic}?" if tokenize(topic) else question


def is_chart(text):
    words = text.split()
    return sum(bool(re.fullmatch(r"[\d.,%–+-]+", w)) for w in words) >= CHART_SHARE * len(words)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Retriever:
    def __init__(self, embed, corpus=CORPUS, added=documents.ADDED):
        """embed: turns a string (or a list of strings) into normalized vectors."""
        self.embed = embed
        with open(corpus / "corpus_v2_chunks.jsonl", encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.vectors = np.load(corpus / "embeddings_v2_e5base.npy")
        topics = read_json(corpus / "lda_topics_v2.json")
        topic_of = {a["chunk_uid"]: a["lda_topic"] for a in topics["chunk_topic_assignment"]}

        # These files are built by different scripts. If one is out of date the
        # results are silently wrong, so stop here instead.
        if len(self.vectors) != len(self.chunks):
            raise ValueError(f"{len(self.vectors)} embeddings for {len(self.chunks)} chunks, "
                             "run generate_embeddings.py again")
        missing = [c["chunk_uid"] for c in self.chunks if c["chunk_uid"] not in topic_of]
        if missing:
            raise ValueError(f"{len(missing)} chunks have no topic, run stek_recompute_topics.py again")
        self.topic = np.array([topic_of[c["chunk_uid"]] for c in self.chunks])

        pages = read_json(corpus / "chunk_pages.json")
        with open(REGISTRY, encoding="utf-8") as f:
            registry = {row["document_id"]: row for row in csv.DictReader(f)}
        web_titles = {}
        for chunk in self.chunks:
            document = registry[chunk["document_id"]]
            chunk["page"] = pages.get(chunk["chunk_uid"])
            chunk["source_url"] = chunk["source_url"] or document["source_url"]
            chunk["document_title"] = document["document_title"]
            chunk["publication_date"] = document["publication_date"]
            if chunk["document_id"] == "website_html":  # the first line of a page is its heading
                heading = chunk["text"].strip().split("\n")[0][:70].strip()
                chunk["document_title"] = f"heidelberg.de: {web_titles.setdefault(chunk['origin'], heading)}"

        self.load_added(added)
        self.topics = [{"id": t["id"], "label": ", ".join(w.capitalize() for w in t["top_words"][:3]),
                        "top_words": t["top_words"], "chunk_count": int(np.sum(self.topic == t["id"]))}
                       for t in topics["topics"]]
        self.level = np.array([c["authority_level"] for c in self.chunks])
        self.chart = np.array([is_chart(c["text"]) for c in self.chunks])
        for chunk in self.chunks:
            chunk["text"] = clean(chunk["text"])
        self.chart |= [not c["text"] for c in self.chunks]
        self.replaced = np.array([c["document_id"] in REPLACED for c in self.chunks])
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.vocabulary = set(self.bm25.idf)

    def load_added(self, folder):
        vectors, topics = [self.vectors], [self.topic]
        for chunks, new in documents.load(folder):
            # The LDA model doesn't know these chunks. Take the most common topic
            # of the 15 most similar chunks that have one.
            nearest = np.argsort(-(new @ self.vectors.T), axis=1)[:, :15]
            topics.append(np.array([np.bincount(self.topic[row]).argmax() for row in nearest]))
            vectors.append(new)
            self.chunks += chunks
        self.vectors, self.topic = np.concatenate(vectors), np.concatenate(topics)

    def embedding_scores(self, query):
        return self.vectors @ self.embed(f"query: {query}")

    def keyword_scores(self, query):
        return self.bm25.get_scores(tokenize(query))

    def rank(self, similarity, keywords, allowed):
        """Merge both rankings with weighted reciprocal rank fusion, best chunk first."""
        points = {}
        for scores, weight in ((similarity, 1), (keywords, KEYWORD_WEIGHT)):
            matches = allowed[scores[allowed] > 0]  # BM25 is 0 for everything without a common word
            order = matches[np.argsort(-scores[matches], kind="stable")][:POOL]
            for position, i in enumerate(order, start=1):
                points[i] = points.get(i, 0) + weight / (RRF_K + position)
        for i in points:
            if self.chunks[i]["document_id"] == "website_html":
                points[i] *= WEB_WEIGHT
        return sorted(points, key=points.get, reverse=True)

    def search(self, question, k=5, citizens=False, topic=None):
        """Return the k best chunks, either from official documents or from citizens."""
        mask = self.level > LAST_OFFICIAL_LEVEL if citizens else self.level <= LAST_OFFICIAL_LEVEL
        mask = mask & ~self.chart
        if topic is not None:
            mask = mask & (self.topic == topic)
        if not PAST.search(question):  # otherwise ideas from 2015 look like current plans
            mask = mask & ~self.replaced
        query = without_plan_name(question)
        similarity = self.embedding_scores(query)
        ranked = self.rank(similarity, self.keyword_scores(query), np.flatnonzero(mask))

        if not citizens and "stek" in question.lower():
            plan = [i for i in ranked if self.level[i] == 1][:MIN_PLAN_CHUNKS]
            ranked = plan + [i for i in ranked if i not in plan]

        results, seen, web = [], set(), 0
        for i in ranked:
            chunk = self.chunks[i]
            text = " ".join(chunk["text"].split())
            is_web = chunk["document_id"] == "website_html"
            if text in seen or (is_web and web == MAX_WEB_CHUNKS):
                continue
            seen.add(text)
            web += is_web
            results.append({**chunk, "score": float(similarity[i])})
            if len(results) == k:
                break
        # models rely most on what they read first, so the adopted strategy comes first
        return results if citizens else sorted(results, key=lambda c: c["authority_level"])

    def single_comments(self, chunks, question, k=8):
        """Split lists of comments and return the k best ones, each as a source of its own.

        With several people in one source, models put them together into one person.
        """
        parts = []
        for chunk in chunks:
            comments = chunk["text"].split("\n")  # clean() puts every comment on its own line
            if len(comments) == 1:
                parts.append(chunk)
                continue
            for comment in comments:
                text = comment.removeprefix("• ")
                if len(tokenize(text)) > 1 and not any(text in p["text"] for p in parts):
                    parts.append({**chunk, "text": text, "authority_level": 5})
        scores = self.embed([f"passage: {p['text']}" for p in parts]) @ self.embed(f"query: {without_plan_name(question)}")
        return [{**parts[i], "score": float(scores[i])} for i in np.argsort(-scores)[:k]]
