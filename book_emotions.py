"""Put books on the same emotional map, using how READERS felt (Goodreads reviews).
Streams reviews, keeps up to 5 per book (saved for the RAG step later), scores them.
Usage: python book_emotions.py   (~30-60 min, once)
"""
import gzip, json, os, requests, numpy as np
import emotion

BASE = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre"
GENRES = ["young_adult", "fantasy_paranormal", "mystery_thriller_crime", "romance",
          "history_biography", "poetry", "comics_graphic"]
PER_BOOK, MAX_LINES = 5, 1_500_000   # reviews kept per book, lines scanned per genre file

books = {b["id"]: b for b in json.load(open("data/books.json", encoding="utf-8"))}
reviews = {}

if os.path.exists("data/reviews.jsonl"):
    for line in open("data/reviews.jsonl", encoding="utf-8"):
        r = json.loads(line); reviews.setdefault(r["book_id"], []).append(r["text"])
    print(f"Reusing saved reviews for {len(reviews)} books")
else:
    for genre in GENRES:
        r = requests.get(f"{BASE}/goodreads_reviews_{genre}.json.gz", stream=True, timeout=60)
        r.raise_for_status()
        with gzip.GzipFile(fileobj=r.raw) as f:
            for n, line in enumerate(f):
                if n >= MAX_LINES:
                    break
                d = json.loads(line)
                bid, text = d["book_id"], (d.get("review_text") or "").strip()
                if bid in books and 80 <= len(text) <= 1500 and len(reviews.get(bid, [])) < PER_BOOK:
                    reviews.setdefault(bid, []).append(text)
        print(f"{genre}: books with reviews so far {len(reviews)}")
    with open("data/reviews.jsonl", "w", encoding="utf-8") as f:
        for bid, texts in reviews.items():
            for t in texts:
                f.write(json.dumps({"book_id": bid, "text": t}, ensure_ascii=False) + "\n")

ids = [b for b in reviews if len(reviews[b]) >= 2]
flat, owner = [], []
for b in ids:
    for t in reviews[b][:3]:                 # 3 reviews per book is enough for the mood
        flat.append(t[:400]); owner.append(b)

# score in chunks and save progress, so a sleep/crash resumes instead of restarting
CHUNK, done_path = 2000, "data/review_scores.npy"
P = np.load(done_path) if os.path.exists(done_path) else np.zeros((0, len(emotion.MOODS)))
print(f"Scoring {len(flat)} reviews for {len(ids)} books ({len(P)} already done)...")
while len(P) < len(flat):
    part = emotion.score(flat[len(P):len(P) + CHUNK], batch_size=64)
    P = np.vstack([P, part]); np.save(done_path, P)
    print(f"  {len(P)}/{len(flat)}")

vecs = {}
for b, p in zip(owner, P):
    vecs.setdefault(b, []).append(p)
book_moods = {b: emotion.to_dict(np.mean(v, axis=0)) for b, v in vecs.items()}
json.dump(book_moods, open("data/book_moods.json", "w"))
print(f"Saved moods for {len(book_moods)} books -> data/book_moods.json")
