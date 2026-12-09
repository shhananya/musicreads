"""Match your music's emotions to books' emotions. No LLM.
Your top distinctive moods each get their own shelf of picks (so one mood can't take over),
books must clearly carry that mood, small hidden-gem bonus, mid-series volumes skipped.
Usage: python match.py            MIN_RATINGS=1000 python match.py
"""
import json, os, re, math, random, numpy as np
from moods import MOODS, MOOD_WORDS

M = list(MOODS)
MIN_RATINGS = int(os.getenv("MIN_RATINGS", 300))
SPIRITUAL = re.compile(r"relig|spiritu|faith|myth|christian|hindu|god|prayer|devotion|buddh|sufi|islam|bible|theolog")
MID_SERIES = re.compile(r"#\s*([2-9]|\d{2,})\b|vol(ume)?\.?\s*([2-9]|\d{2,})\b", re.I)

me = json.load(open("data/my_emotions.json"))
books = {b["id"]: b for b in json.load(open("data/books.json", encoding="utf-8"))}
moods = json.load(open("data/book_moods.json"))
vec = lambda d: np.array([d[m] for m in M])

ids = [b for b in moods if b in books and books[b].get("ratings", 0) >= MIN_RATINGS
       and not MID_SERIES.search(books[b]["title"])]
B = np.array([vec(moods[b]) for b in ids])
# "devotion" in reviews usually means "devoted fan": only trust it for spiritual/mythology books
dev = M.index("devotion")
spiritual = np.array([bool(SPIRITUAL.search(books[b]["description"].lower())) for b in ids])
B[~spiritual, dev] = 0
B = B / B.sum(axis=1, keepdims=True)

you = vec(me["profile"])
base = vec(me["baseline"]) if me.get("baseline") else np.full(len(M), 1 / len(M))
logr = lambda v, ref: np.log((v + 1e-3) / (ref + 1e-3))
u = logr(you, base)                       # what's distinctive about you
D = logr(B, B.mean(axis=0))               # what's distinctive about each book
unit = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)
overall = unit(D) @ unit(u)
pop = np.array([books[b]["ratings"] for b in ids])
gem = 1 - np.log(pop) / np.log(pop.max())

# your top 3 distinctive moods each get a shelf: 4 / 3 / 3 picks
top = [M[i] for i in np.argsort(-u)[:3]]
shelves = dict(zip(top, [4, 3, 3]))

TEMPLATES = {
    "devotion": ["You keep {song} close. This one has the same quiet faith.",
                 "For the part of you that hums {song} without thinking.",
                 "Gods, stories and a lot of heart. Same energy as {song}."],
    "heartbreak": ["For when {song} is on repeat and you're not ready to talk about it.",
                   "Readers said it hurt in a good way. So does {song}.",
                   "Same ache as {song}, just with more pages."],
    "longing": ["Same longing as {song}. Bring tea.", "For the version of you that plays {song} on long drives.",
                "Readers kept saying they missed it after it ended. Sounds like {song}."],
    "love": ["Soft, sincere, a little old-fashioned. Very {artist} of you.",
             "For when {song} is playing and you're pretending not to be a romantic."],
    "joy": ["Pure {song} energy, in book form.", "Readers called it a good time. Like {song}, no notes."],
    "hope": ["The quiet hope of {song}, stretched over 300 pages.", "For the {artist} part of your brain that believes things work out."],
    "defiance": ["A little bit of fight, like {song}.", "Readers loved how it refused to play nice. Very {artist}."],
    "wonder": ["Same wide-eyed feeling as {song}.", "For when {song} makes everything feel bigger."],
    "unease": ["Slightly unsettling, in the best way. Like {song} at 2am.", "Readers couldn't shake it. Same as {song}."],
}

songs = me["songs"]
rnd = random.Random(7)
print(f"\nYou're {math.exp(u.max()):.1f}x more {MOOD_WORDS[top[0]]} than most playlists. "
      f"Also big on {MOOD_WORDS[top[1]]} and {MOOD_WORDS[top[2]]}.\n")
used, n = set(), 0
for mood, k in shelves.items():
    j = M.index(mood)
    strong = D[:, j] > np.percentile(D[:, j], 85)               # book clearly carries this mood
    score = np.where(strong, 0.6 * unit(D)[:, j] + 0.25 * overall + 0.15 * gem, -9)
    picks = [i for i in np.argsort(-score) if ids[i] not in used][:k]
    own = [s for s in songs if s["top"] == mood]               # songs that are mainly this mood
    mood_songs = sorted(own or songs, key=lambda s: -s["moods"][mood])[:3]
    print(f"── {MOOD_WORDS[mood].capitalize()} ──")
    for i in picks:
        used.add(ids[i]); n += 1
        b, s = books[ids[i]], rnd.choice(mood_songs)
        line = rnd.choice(TEMPLATES[mood]).format(song=s["track"], artist=s["artist"])
        print(f"{n}. {b['title']} — {b['authors']}  [{b['ratings']} ratings]")
        print(f"   {line}\n")
