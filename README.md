# MusicReads 🎧📚

**Connect your music. Get books that feel the way your playlist sounds.**

Most "music → book" ideas ask a chatbot to guess. MusicReads doesn't. It reads what your songs are actually about, works out how they *feel*, and matches them to books based on how real readers felt reading them, all with models it trains and runs itself.

> Work in progress: core pipeline works end to end; web app and evaluation numbers coming next.

## How it works

```
Spotify top tracks ──► lyrics (LRCLIB) ──► multilingual emotion model ─┐
                  └──► sound tags (MusicBrainz) ──► mood mapping ──────┴─► your mood profile
                                                                           (vs. an average playlist)
Goodreads books ──► reader reviews ──► same emotion model ──► book mood profiles
                                                                           │
                         emotional match + hidden-gem bonus + MMR ◄───────┘
                                          │
                                   10 books + plain-English reasons
```

1. **Your music.** Top 50 tracks from Spotify. Lyrics are analysed in memory and never stored or shown.
2. **Emotions in ~100 languages.** A logistic-regression head trained on Google's GoEmotions dataset (English), on top of `multilingual-e5-base` embeddings. Because the embedding space is shared across languages, the classifier transfers to Hindi, Urdu, Punjabi, Spanish, Korean and more *without* training data in those languages (cross-lingual transfer). The 28 GoEmotions labels are grouped into 9 moods, plus a custom **devotion** mood GoEmotions doesn't have, trained from hand-written multilingual seed sentences.
3. **How it sounds, not just what it says.** Lyrics alone call "Call Me Maybe" anxious. Crowd tags from MusicBrainz ("upbeat", "melancholic", "devotional") are blended in at 35%.
4. **What's distinctive about you.** Every playlist mentions "love". Your profile is compared against a ~100-song cross-language baseline playlist, so the result is *"you're 1.8× more longing than most"*, not *"your music is about love"*.
5. **Books, by how they felt to read.** ~12k Goodreads books (40–25k ratings, ≥3.8★: proven but not bestsellers), each scored from real reader reviews, not marketing blurbs.
6. **Matching without an LLM.** Cosine similarity between your distinctive moods and each book's distinctive moods, a small hidden-gem bonus, and **MMR** so the 10 picks aren't all the same flavour. Reasons are written from templates filled with your actual songs.

## Run it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# .env needs: SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET  (developer.spotify.com, redirect http://127.0.0.1:8888/callback)

python fetch_goodreads.py       # books (UCSD Goodreads dataset)
python train_emotion_head.py    # train the multilingual emotion classifier
python build_baseline.py        # score the "average playlist"
python song_emotions.py         # your music -> mood profile
python book_emotions.py         # books -> mood profiles from reviews
python match.py                 # your matches
```

## Files

| File | What it does |
|---|---|
| `moods.py` | Mood definitions, label grouping, devotion seed sentences |
| `train_emotion_head.py` | Trains + evaluates the multilingual emotion classifier |
| `emotion.py` | Loads the encoder + classifier, scores any text |
| `song_emotions.py` | Spotify → lyrics + sound tags → your mood profile |
| `build_baseline.py` | Mood profile of an average cross-language playlist |
| `fetch_goodreads.py` | Streams the Goodreads dataset, keeps hidden gems |
| `book_emotions.py` | Reader reviews → book mood profiles (resumable) |
| `match.py` | Emotional matching, gem bonus, MMR, reasons |

## Roadmap

- [ ] Web app (FastAPI + Next.js), Wrapped-style story slides and share cards
- [ ] RAG "ask about this book" over reader reviews, with citations
- [ ] Offline evaluation (Recall@10 on held-out Goodreads reading data) and a v1-vs-v2 comparison
- [ ] Fine-tuned bi-encoder for themes, cross-encoder reranking
- [ ] Book Blend (one book two friends would both love), reader archetypes
- [ ] Newer books (Hardcover API) and mythology / spiritual fiction

## Notes

- Spotify apps in development mode are limited to a handful of allow-listed users; public access will use a playlist-link mode.
- Book data: UCSD Goodreads dataset (Wan & McAuley, RecSys 2018; Wan et al., ACL 2019), used for non-commercial research. Lyrics via LRCLIB; tags via MusicBrainz.

Built by Ananya Sharma.
