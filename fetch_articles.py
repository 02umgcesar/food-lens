"""Download one Wikipedia article per dish into data/articles/<dish>.json.

Run from the project folder:  python fetch_articles.py
Wikipedia text is licensed CC BY-SA 4.0, so keep the url when showing it.
"""
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "FoodArticleFetcher/0.1 (educational script)"}
OUT = Path(__file__).parent / "data" / "articles"

# dish name (same as JSON/class_names.json) -> Wikipedia title, how well it matches
ARTICLES = {
    "baby_back_ribs": ("Pork ribs", "broader"),
    "baklava": ("Baklava", "exact"),
    "beef_carpaccio": ("Carpaccio", "exact"),
    "beef_tartare": ("Steak tartare", "exact"),
    "beet_salad": ("Beetroot", "broader"),  # no beet salad article exists
    "beignets": ("Beignet", "exact"),
    "bibimbap": ("Bibimbap", "exact"),
    "bread_pudding": ("Bread pudding", "exact"),
    "breakfast_burrito": ("Breakfast burrito", "exact"),
    "bruschetta": ("Bruschetta", "exact"),
}

# Sections with no useful content about the dish
SKIP = {"references", "external links", "see also", "notes", "further reading",
        "bibliography", "gallery", "sources", "citations", "footnotes"}


def fetch(title):
    params = urllib.parse.urlencode({
        "action": "query", "format": "json", "formatversion": 2, "redirects": 1,
        "prop": "extracts|info", "explaintext": 1, "inprop": "url", "titles": title,
    })
    request = urllib.request.Request(f"{API}?{params}", headers=HEADERS)
    with urllib.request.urlopen(request, timeout=20) as response:
        page = json.load(response)["query"]["pages"][0]
    if page.get("missing") or not page.get("extract"):
        raise ValueError(f"No article text for {title!r}")
    return page


def split_sections(text):
    """Split on == Heading == lines, dropping skipped sections and their subsections."""
    parts = re.split(r"^(={2,6})\s*(.+?)\s*\1\s*$", text, flags=re.M)
    sections = [{"heading": "Introduction", "text": parts[0].strip()}]
    skip_level = None
    for marks, heading, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        level = len(marks)
        if skip_level and level > skip_level:
            continue
        skip_level = level if heading.lower() in SKIP else None
        if skip_level is None and body.strip():
            sections.append({"heading": heading, "text": body.strip()})
    return sections


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for dish, (title, match) in ARTICLES.items():
        page = fetch(title)
        article = {
            "dish": dish,
            "title": page["title"],
            "match": match,
            "url": page["canonicalurl"],
            "revision": page["lastrevid"],
            "license": "CC BY-SA 4.0",
            "sections": split_sections(page["extract"]),
        }
        path = OUT / f"{dish}.json"
        path.write_text(json.dumps(article, indent=2, ensure_ascii=False), encoding="utf-8")
        words = sum(len(s["text"].split()) for s in article["sections"])
        print(f"{dish:18} {page['title']:18} {match:8} {len(article['sections']):3} sections {words:6} words")
        time.sleep(0.5)


if __name__ == "__main__":
    main()
