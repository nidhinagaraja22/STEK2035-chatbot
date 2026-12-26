# STEK 2035: what Heidelberg plans and what people say about it

![Start page of the chatbot](docs/screenshot.png)

Heidelberg's urban development plan (Stadtentwicklungskonzept 2035, STEK) is spread over more than
1,000 pages of PDFs. About half of the text is not policy at all but comments from citizens. An
ordinary chatbot mixes the two and will happily present somebody's wish as a decision of the city.

This one keeps them apart. You ask a question once and get two answers next to each other: one from
the city's own documents, one from the public participation. The answers cite their sources, for the
main documents down to the PDF page. Everything runs locally, no question leaves the machine.

The city already has a general assistant, [Lumi](https://www.heidelberg.de/Digitale-Stadt/startseite/projekte/ki-buergerassistenz+lumi.html).
This project covers one plan only, but shows who said what.

## Running it

You need Python 3.10+ and [Ollama](https://ollama.com).

```bash
ollama pull gemma3:4b
pip install -r backend/requirements.txt
OLLAMA_MODEL=gemma3:4b python -m uvicorn backend.rag_server:app --port 8000
```

Open http://localhost:8000. The first question takes longer because the embedding model (about 1 GB)
is downloaded and loaded. On Windows set the variable first: `set OLLAMA_MODEL=gemma3:4b`. With a large
GPU leave it out, the default is `qwen2.5:32b`.

On the Data Lab (JupyterHub) one command does all of this. Models and packages are kept in `~/vault`, the only
folder that survives a restart:

```bash
bash scripts/datalab.sh                 # or: bash scripts/datalab.sh gemma3:27b
```

The Data Lab doesn't forward web pages, so the chatbot opens in a notebook there: `chatbot.ipynb`.

| Endpoint | |
|---|---|
| `POST /compare` | `{message, language}`: both answers with sources |
| `POST /chat` | `{message, language, topic, top_k}`: one answer |
| `GET /topics` | LDA topics that can be used as a filter |
| `GET /documents` | everything the answers are based on |
| `POST /documents`, `DELETE /documents/{id}` | add or remove a PDF, needs the admin token |

`language` is `de`, `en` or `einfach` (Einfache Sprache).

The picture of Heidelberg on the start page is a drawing (`backend/static/heidelberg.svg`). To use a photo,
save it as `heidelberg.jpg` in the same folder. An evening photo with a calm left side works best.

## Languages

Questions can be asked in German or English, and the answer language is chosen separately. The documents
are German, so an English question is translated by the model before searching. Without that the keyword
search finds nothing. The answer is written and checked in German and then translated. The German text can be opened below each
translation, because the translation itself is not checked.
`/?lang=en&frage=cycling` links straight to an English answer.

## New documents

The city keeps publishing reports. They can be added while the chatbot is running, the next question
already uses them. Set a password first:

```bash
export STEK_ADMIN_TOKEN=something-long
```

- **By hand:** open http://localhost:8000/verwalten and upload a PDF.
- **Automatically:** `python scripts/check_website.py --every 24` looks at the city's STEK pages once a day
  and adds PDFs it doesn't know yet. `--dry-run` only shows what is new.

Every document needs one decision: is the city speaking or are citizens? For uploads a person decides,
for the website it depends on the page the PDF was found on. PDFs that are already in the corpus and scans
without text are rejected. If an old and a new report disagree, the model is told to use the newer one.

Only PDFs are updated this way. The text of the web pages is still the scraped version.

## How it works

1. **Corpus.** 19 PDFs and 117 web pages from heidelberg.de, split into 3,653 chunks. Each chunk has
   an authority level from 1 (the STEK itself) to 5 (a single comment).
2. **Search.** Multilingual E5 embeddings and BM25, merged with reciprocal rank fusion. Levels 1 to 3 and
   4 to 5 are searched separately.
3. **Answer.** A local model writes the answer from five chunks. The online participation report is a list of
   short comments. Each one becomes a source of its own, otherwise the model turns three people into one.
4. **Check.** `backend/check.py` compares every sentence with the sources before it is shown. Sentences that
   share too few words with any source or contain nouns that appear nowhere in the corpus are deleted, wrong
   source numbers are corrected. The same goes for numbers and reasons that are in none of the sources. The page
   says how many statements were deleted. Translations with changed numbers or lost sources are done again.

Some rules in `backend/retrieval.py` look odd without the reason behind them:

- "STEK 2035" is removed from the question before searching. Every web page about the plan contains the
  name, so those pages used to fill the results: in our test, questions with "STEK" in them failed 9 out
  of 14 times, other questions 2 out of 34 times.
- At most two of the five chunks may be web pages, for the same reason. They also count a little less,
  because they have no date.
- Keywords count half as much as embeddings. With equal weight they pushed out good results.
- The city development plan of 2015 is only searched if the question is about the past. The STEK replaced it,
  but ideas from 2015 ended up in answers about current plans.
- 46 chunks are charts that lost their labels when the PDFs were read. They are skipped, because the model
  turned loose numbers into facts.
- If the question mentions the STEK, at least two chunks have to come from the STEK.

## Does it work?

48 questions with known answers, five chunks each, measured with `python eval/check_retrieval.py`:

| | embeddings only | now |
|---|---|---|
| right document found | 79 % | 88 % |
| right document found, question names the STEK | 54 % | 86 % |
| exact passage found | 48 % | 62 % |
| exact passage found, question names the STEK | 7 % | 43 % |

The answers were checked by hand as well: 8 questions, answered by `qwen2.5:32b` and compared with their sources
sentence by sentence (`eval/save_answers.py`). Of 56 sentences 41 were right, 11 imprecise and 4 wrong, for example
an idea that was presented as a plan. The code has been changed since then and the check has not been repeated.

Limits we know about:

- 48 questions are few: one question more or less is 2 %. The right passages were collected with keyword search, which favours BM25.
- The rules above were found with these same questions. New questions would be a fairer test.
- For 18 questions the exact passage is still missing.
- Only one of the 48 answers is on a web page, so these numbers say nothing about the web pages.
- Web pages have no date and can be out of date. One still says 800 new homes a year, the STEK says 600.
  Two old brochures with the same problem are only used for questions about the past.
- The check works on words. It removes invented terms, sentences from nowhere and an added "nicht", but other
  ways of twisting a statement still get through. The source is one click away for that reason.

## Files

```
backend/        server, search and the demo page
corpus/         chunks, embeddings, topics, document registry, added/ for new documents
eval/           retrieval check
experiments/    earlier search strategies, metrics and model comparisons
scripts/        text extraction, embeddings, topics, page numbers, website check
tests/          run with: pip install -r requirements-dev.txt && python -m pytest
stek_output/    extracted text and topic modelling, see docs/topic-modelling.md
```

Course project, AI Strategy module, SRH Heidelberg.
