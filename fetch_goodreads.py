"""Step 1 (v2): stream books from the UCSD Goodreads dataset and keep the hidden gems.
Streams the files (no giant download) and stops after enough books per genre.
"""
import gzip, json, requests

BASE = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads"
GENRES = ["young_adult", "fantasy_paranormal", "mystery_thriller_crime", "romance",
          "history_biography", "poetry", "comics_graphic"]
PER_GENRE = 2500                 # books kept per genre
MIN_RATINGS, MAX_RATINGS = 40, 25000   # real books, but not mega-bestsellers
SKIP_SHELVES = {"to-read", "currently-reading", "favorites", "favourites", "owned", "books-i-own",
                "kindle", "library", "ebook", "ebooks", "default", "to-buy", "wish-list", "owned-books",
                "my-books", "read", "dnf", "audiobook", "audiobooks", "re-read", "my-library", "shelfari-favorites"}


def stream(url):
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    with gzip.GzipFile(fileobj=r.raw) as f:
        for line in f:
            yield json.loads(line)


print("Loading author names (one-time, ~1-2 min)...")
authors = {a["author_id"]: a["name"] for a in stream(f"{BASE}/goodreads_book_authors.json.gz")}
print(f"  {len(authors)} authors")

books, seen = [], set()
for genre in GENRES:
    kept = 0
    for b in stream(f"{BASE}/byGenre/goodreads_books_{genre}.json.gz"):
        try:
            n = int(b.get("ratings_count") or 0); avg = float(b.get("average_rating") or 0)
        except ValueError:
            continue
        desc = (b.get("description") or "").strip()
        lang = b.get("language_code") or ""
        if not (MIN_RATINGS <= n <= MAX_RATINGS) or avg < 3.8 or len(desc) < 200:
            continue
        if lang and not lang.startswith("en"):
            continue
        names = ", ".join(authors.get(a["author_id"], "") for a in b.get("authors", [])[:2]).strip(", ")
        key = (b["title"].lower(), names)
        if key in seen or not names:
            continue
        seen.add(key)
        shelves = [s["name"] for s in b.get("popular_shelves", []) if s["name"] not in SKIP_SHELVES][:20]
        books.append({
            "id": b["book_id"], "title": b["title"], "authors": names,
            "description": f"Reader shelves: {', '.join(shelves)}. {desc[:1200]}",
            "categories": genre, "cover": b.get("image_url", ""), "link": b.get("link", ""),
            "ratings": n, "rating": avg,
        })
        kept += 1
        if kept >= PER_GENRE:
            break
    print(f"{genre}: kept {kept} (total {len(books)})")

with open("data/books.json", "w", encoding="utf-8") as f:
    json.dump(books, f, ensure_ascii=False)
print(f"Saved {len(books)} books to data/books.json")
