# vector.py
import hashlib
import json
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

DATA = Path(__file__).parent / "data"
DB_LOCATION = Path.home() / ".chroma" / "food101"  # outside Desktop, so iCloud leaves it alone
MAX_CHARS = 1200  # mxbai-embed-large only reads 512 tokens at a time
# mxbai-embed-large expects this in front of questions, but not in front of documents
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def split_text(text):
    """Split long text into pieces of up to MAX_CHARS, between lines or sentences."""
    parts = []
    for line in text.split("\n"):
        parts += [line] if len(line) <= MAX_CHARS else re.split(r"(?<=[.!?])\s+", line)
    pieces = [""]
    for part in parts:
        if pieces[-1] and len(pieces[-1]) + len(part) > MAX_CHARS:
            pieces.append("")
        pieces[-1] = f"{pieces[-1]}\n{part}".strip()
    return pieces


def group_recipe(sections):
    """Join "Ingredients: Pastry" and "Ingredients: Syrup" into one "Ingredients" section."""
    groups = {}
    for section in sections:
        heading, _, part = section["heading"].partition(": ")
        text = f"{part}:\n{section['text']}" if part else section["text"]
        groups.setdefault(heading, []).append(text)
    return [{"heading": h, "text": "\n".join(texts)} for h, texts in groups.items()]


def load_documents():
    """Turn every article and recipe into passages tagged with their dish."""
    documents = []
    for folder, kind in (("articles", "article"), ("recipes", "recipe")):
        for path in sorted((DATA / folder).glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            dish = data["dish"]
            sections = group_recipe(data["sections"]) if kind == "recipe" else data["sections"]
            for section in sections:
                for text in split_text(section["text"]):
                    content = f"{dish.replace('_', ' ')} {kind} - {section['heading']}\n{text}"
                    documents.append(Document(
                        # The id comes from the content, so edited passages get a new id
                        id=hashlib.sha256(content.encode()).hexdigest()[:16],
                        page_content=content,
                        metadata={"dish": dish, "type": kind, "heading": section["heading"],
                                  "title": data["title"], "url": data["url"]},
                    ))
    return documents


def sync(documents):
    """Embed new or changed passages and remove old ones."""
    stored = set(vector_store.get(include=[])["ids"])
    current = {d.id: d for d in documents}
    new = [d for i, d in current.items() if i not in stored]
    old = list(stored - current.keys())
    if new:
        for i in range(0, len(new), 200):  # in batches, so an interruption doesn't lose everything
            vector_store.add_documents(new[i:i + 200])
            print(f"embedded {min(i + 200, len(new))} of {len(new)}", flush=True)
    if old:
        vector_store.delete(ids=old)
    print(f"{len(current)} passages ready ({len(new)} added, {len(old)} removed)")


vector_store = Chroma(
    collection_name="food_lens",
    persist_directory=str(DB_LOCATION),
    embedding_function=OllamaEmbeddings(model="mxbai-embed-large"),
)


def search(question, dish, k=4):
    """Find the k passages about this dish that best match the question."""
    return vector_store.similarity_search(QUERY_PREFIX + question, k=k, filter={"dish": dish})


# Run "python vector.py" after changing anything in data/. Importing this file doesn't sync.
if __name__ == "__main__":
    sync(load_documents())
