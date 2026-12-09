"""Your top tracks -> lyrics mood (multilingual model) + sound mood (MusicBrainz tags)
-> your profile, compared with an average playlist. Lyrics are analysed, never stored.
Usage: python song_emotions.py
"""
import json, os, re, time, requests, numpy as np
import spotipy
from spotipy.oauth2 import SpotifyOAuth
from dotenv import load_dotenv
from moods import MOODS
import emotion

load_dotenv()
UA = {"User-Agent": "MusicReads/0.1 ( student project )"}
MOOD_LIST = list(MOODS)

# MusicBrainz crowd tags -> moods (how the music SOUNDS)
TAG_MAP = {
    "joy": ["happy", "upbeat", "party", "dance", "fun", "bubblegum", "feel good", "energetic", "disco", "bhangra"],
    "heartbreak": ["sad", "melancholic", "melancholy", "depressing", "breakup", "tearjerker", "emo"],
    "love": ["romantic", "love", "ballad", "sentimental", "ghazal"],
    "longing": ["nostalgic", "nostalgia", "yearning", "wistful", "bittersweet"],
    "hope": ["uplifting", "hopeful", "inspirational", "anthem"],
    "defiance": ["angry", "punk", "aggressive", "rebellious", "hardcore", "rap rock", "protest"],
    "wonder": ["dreamy", "atmospheric", "ethereal", "psychedelic", "ambient", "dream pop"],
    "unease": ["dark", "eerie", "haunting", "creepy", "anxious"],
    "devotion": ["devotional", "bhajan", "religious", "spiritual", "christian", "gospel", "kirtan",
                 "hindu", "sufi", "qawwali", "chant", "worship", "mantra", "stotram", "aarti"],
}


def spotify():
    return spotipy.Spotify(auth_manager=SpotifyOAuth(
        client_id=os.environ["SPOTIFY_CLIENT_ID"], client_secret=os.environ["SPOTIFY_CLIENT_SECRET"],
        redirect_uri="http://127.0.0.1:8888/callback",
        scope="user-top-read user-read-recently-played"))


def clean(title):
    title = re.sub(r"\s*[\(\[].*?[\)\]]", "", title)          # (feat. X), (Taylor's Version)
    return re.split(r"\s+-\s+|,\s*From\b", title)[0].strip()


def lyrics(track, artist, duration_s=None):
    try:
        r = requests.get("https://lrclib.net/api/search", headers=UA, timeout=15,
                         params={"track_name": clean(track), "artist_name": artist})
        hits = [h for h in r.json() if h.get("plainLyrics")]
    except Exception:
        return None
    if not hits:
        return None
    if duration_s:
        hits.sort(key=lambda h: abs((h.get("duration") or 0) - duration_s))
    return hits[0]["plainLyrics"]


def lyric_moods(text):
    lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 3]
    chunks = [" ".join(lines[i:i + 4]) for i in range(0, len(lines), 4)][:16] or [text[:500]]
    return emotion.score(chunks).mean(axis=0)


_artist_tags = {}


def _mb(kind, query):
    try:
        r = requests.get(f"https://musicbrainz.org/ws/2/{kind}/", headers=UA, timeout=15,
                         params={"query": query, "fmt": "json", "limit": 1})
        time.sleep(1.1)                                         # MusicBrainz asks for 1 request/sec
        items = r.json().get(f"{kind}s", [])
        return [t["name"].lower() for t in (items[0].get("tags", []) if items else [])]
    except Exception:
        return []


def sound_moods(track, artist):
    """Mood vector from crowd tags on the recording + artist, or None if no mood tags."""
    tags = _mb("recording", f'recording:"{clean(track)}" AND artist:"{artist}"')
    if artist not in _artist_tags:
        _artist_tags[artist] = _mb("artist", f'artist:"{artist}"')
    tags += _artist_tags[artist]
    v = np.zeros(len(MOOD_LIST))
    for tag in tags:
        for mood, words in TAG_MAP.items():
            if any(w in tag for w in words):
                v[MOOD_LIST.index(mood)] += 1
    return (v / v.sum(), tags) if v.sum() else (None, tags)


def song_vector(track, artist, duration_s=None, use_tags=True):
    text = lyrics(track, artist, duration_s)
    lv = lyric_moods(text) if text else None
    sv, tags = sound_moods(track, artist) if use_tags else (None, [])
    if lv is None and sv is None:
        return None, tags
    if lv is None:
        return sv, tags
    if sv is None:
        return lv, tags
    return 0.65 * lv + 0.35 * sv, tags   # lyrics say what it's about, tags say how it sounds


def profile(vectors, weights):
    v = sum(w * x for w, x in zip(weights, vectors))
    return v / v.sum()


if __name__ == "__main__":
    sp = spotify()
    tracks = sp.current_user_top_tracks(limit=50, time_range="medium_term")["items"]
    print(f"Got your top {len(tracks)} tracks. Reading lyrics + sound tags (~2 min)...")
    emotion.load()

    songs, vecs, weights = [], [], []
    for rank, t in enumerate(tracks, 1):
        name, artist = t["name"], t["artists"][0]["name"]
        v, tags = song_vector(name, artist, t["duration_ms"] / 1000)
        if v is None:
            print(f"  {rank:>2}. {clean(name)} - {artist}: (no lyrics or tags)"); continue
        d = emotion.to_dict(v)
        top = max(d, key=d.get)
        songs.append({"rank": rank, "track": clean(name), "artist": artist, "moods": d, "top": top})
        vecs.append(v); weights.append(1 / rank ** 0.5)
        print(f"  {rank:>2}. {clean(name)} - {artist}: {top}")

    you = profile(vecs, weights)
    base = None
    if os.path.exists("data/baseline.json"):
        base = np.array([json.load(open("data/baseline.json"))["profile"][m] for m in MOOD_LIST])

    json.dump({"profile": emotion.to_dict(you), "baseline": emotion.to_dict(base) if base is not None else None,
               "songs": songs}, open("data/my_emotions.json", "w"), indent=1, ensure_ascii=False)

    print(f"\nYour music, by mood ({len(songs)} songs):")
    for m, v in sorted(zip(MOOD_LIST, you), key=lambda x: -x[1]):
        line = f"  {m:<11} {'█' * round(v * 60):<20} {v * 100:4.0f}%"
        if base is not None:
            line += f"   {v / base[MOOD_LIST.index(m)]:.1f}x an average playlist"
        print(line)
    if base is not None:
        ratio = you / base
        m = MOOD_LIST[int(ratio.argmax())]
        best = max(songs, key=lambda s: s["moods"][m])
        print(f"\nThe headline: you're {ratio.max():.1f}x more {m} than most playlists. "
              f"Exhibit A: {best['track']}.")
    else:
        print("\n(Run build_baseline.py to compare against an average playlist.)")
