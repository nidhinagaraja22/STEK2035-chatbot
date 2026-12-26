"""Ask the running chatbot the same questions every time and save what it says.

    python eval/save_answers.py

Writes eval/answers_<model>.json, so two models can be compared. The questions are
English because then the file has both the checked German text and the translation.
"""
import json
import sys
import time
from pathlib import Path

import requests

SERVER = "http://localhost:8000"
QUESTIONS = [
    "What do citizens say about cars in the old town?",
    "How does the city want to create affordable housing?",
    "What is planned for cycling?",
    "How is Heidelberg preparing for heat in summer?",
    "What is planned for Patrick-Henry-Village?",
    "What do citizens want for young people?",
    "How should the banks of the Neckar change?",
    "What does the city plan for culture?",
]

try:
    # the first start downloads the embedding model
    model = requests.get(f"{SERVER}/health", timeout=900).json()["ollama_model"]
except requests.ConnectionError:
    sys.exit("The chatbot is not running. Start it in another Terminal window first.")
path = Path(__file__).parent / f"answers_{model.replace(':', '-').replace('/', '-')}.json"
answers = []
for question in QUESTIONS:
    start = time.time()
    response = requests.post(f"{SERVER}/compare", json={"message": question, "language": "en"}, timeout=900)
    seconds = round(time.time() - start)
    if response.status_code == 503:
        sys.exit(f"{response.json()['detail']}\nIs Ollama running, and is {model} in the list of `ollama list`?")
    answers.append({"question": question, "seconds": seconds, "status": response.status_code, **response.json()})
    path.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{seconds:4} s  {question}")
print("Saved", path)
