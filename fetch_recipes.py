"""Download one Wikibooks Cookbook recipe per dish into data/recipes/<dish>.json.

Run from the project folder:  python fetch_recipes.py
Wikibooks text is licensed CC BY-SA 4.0, so keep the url when showing it.
"""
import html
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://en.wikibooks.org/w/api.php"
HEADERS = {"User-Agent": "FoodArticleFetcher/0.1 (educational script)"}
OUT = Path(__file__).parent / "data" / "recipes"

# dish name (same as JSON/class_names.json) -> Wikibooks Cookbook page
RECIPES = {
    "baby_back_ribs": "Baby Back Ribs",
    "baklava": "Baklava I",
    "beef_carpaccio": "Beef Carpaccio I",
    "beef_tartare": "Steak Tartare",
    "bibimbap": "Bibimbap",
    "bread_pudding": "Bread Pudding",
    "breakfast_burrito": "Breakfast Burrito",
    "bruschetta": "Bruschetta",
}
SKIP = {"references", "external links", "see also", "gallery"}


def fetch(titles):
    """Get every page in one request, because Wikibooks limits rapid requests."""
    params = urllib.parse.urlencode({
        "action": "query", "format": "json", "formatversion": 2, "redirects": 1,
        "prop": "revisions|info", "rvprop": "ids|content", "rvslots": "main",
        "inprop": "url", "titles": "|".join(f"Cookbook:{t}" for t in titles),
    })
    request = urllib.request.Request(f"{API}?{params}", headers=HEADERS)
    with urllib.request.urlopen(request, timeout=30) as response:
        pages = json.load(response)["query"]["pages"]
    return {p["title"].removeprefix("Cookbook:"): p for p in pages}


def clean(text):
    """Turn wiki markup into plain text, keeping bullets and numbered steps."""
    text = re.sub(r"<!--.*?-->|<ref[^>]*/>|<ref.*?</ref>|<gallery.*?</gallery>", "", text, flags=re.S)
    text = re.sub(r"\{\{\s*(?:convert|cvt)\|([^|}]+)\|([^|}]+)[^}]*\}\}", r"\1 \2", text, flags=re.I)
    while re.search(r"\{\{[^{}]*\}\}", text):
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"\[\[(?:File|Image|Category):(?:[^\[\]]|\[\[[^\]]*\]\])*\]\]", "", text, flags=re.I)
    text = re.sub(r"^\[\[[a-z-]{2,12}:[^\]]*\]\]\s*$", "", text, flags=re.M)  # other-language links
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", text)
    text = re.sub(r"<[^>]+>|__\w+__|'{2,}", "", text)
    lines, step = [], 0
    for line in html.unescape(text).splitlines():
        line = line.strip()
        if re.match(r"#[^*#:]", line):
            step += 1
            line = f"{step}. {line[1:].strip()}"
        elif re.match(r"[*#:]+", line):
            line = "- " + re.sub(r"^[*#:]+\s*", "", line)
        elif line:
            step = 0
        if line and not line.startswith("|"):
            lines.append(line)
    return "\n".join(lines)


def split_sections(wikitext):
    """Split on == Heading == lines, naming subsections like "Ingredients: Syrup"."""
    parts = re.split(r"^(={2,6})\s*(.+?)\s*\1\s*$", wikitext, flags=re.M)
    sections = [{"heading": "Introduction", "text": clean(parts[0])}]
    parents = {}
    for marks, heading, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        level = len(marks)
        parents = {k: v for k, v in parents.items() if k < level}
        parents[level] = clean(heading)
        sections.append({"heading": ": ".join(parents.values()), "text": clean(body)})
    return [s for s in sections if s["text"] and s["heading"].lower() not in SKIP]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pages = fetch(RECIPES.values())
    for dish, title in RECIPES.items():
        page = pages.get(title, {"missing": True})
        if page.get("missing"):
            print(f"{dish:18} MISSING: {title}")
            continue
        revision = page["revisions"][0]
        recipe = {
            "dish": dish,
            "title": title,
            "url": page["canonicalurl"],
            "revision": revision["revid"],
            "license": "CC BY-SA 4.0",
            "sections": split_sections(revision["slots"]["main"]["content"]),
        }
        path = OUT / f"{dish}.json"
        path.write_text(json.dumps(recipe, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{dish:18} {title:18} {[s['heading'] for s in recipe['sections']]}")


if __name__ == "__main__":
    main()
