"""Score a mixed 'average playlist' so your profile can be compared against it.
Usage: python build_baseline.py   (~5 min, once)
"""
import json, numpy as np
from song_emotions import song_vector, profile, clean
from moods import MOODS
import emotion

SONGS = [
    # global pop / rock
    ("Shape of You", "Ed Sheeran"), ("Blinding Lights", "The Weeknd"), ("Levitating", "Dua Lipa"),
    ("bad guy", "Billie Eilish"), ("Uptown Funk", "Mark Ronson"), ("Someone Like You", "Adele"),
    ("Happy", "Pharrell Williams"), ("Perfect", "Ed Sheeran"), ("Shallow", "Lady Gaga"),
    ("Stay", "The Kid LAROI"), ("As It Was", "Harry Styles"), ("drivers license", "Olivia Rodrigo"),
    ("Flowers", "Miley Cyrus"), ("Anti-Hero", "Taylor Swift"), ("Shake It Off", "Taylor Swift"),
    ("Bohemian Rhapsody", "Queen"), ("Hotel California", "Eagles"), ("Wonderwall", "Oasis"),
    ("Mr. Brightside", "The Killers"), ("Yellow", "Coldplay"), ("Viva La Vida", "Coldplay"),
    ("Smells Like Teen Spirit", "Nirvana"), ("Sweet Child O' Mine", "Guns N' Roses"),
    ("Rolling in the Deep", "Adele"), ("Thinking Out Loud", "Ed Sheeran"), ("Believer", "Imagine Dragons"),
    ("Counting Stars", "OneRepublic"), ("Radioactive", "Imagine Dragons"), ("Let It Be", "The Beatles"),
    ("Hey Jude", "The Beatles"), ("Imagine", "John Lennon"), ("Dancing Queen", "ABBA"),
    ("Billie Jean", "Michael Jackson"), ("Don't Stop Believin'", "Journey"), ("Fix You", "Coldplay"),
    ("Riptide", "Vance Joy"), ("Ho Hey", "The Lumineers"), ("Pompeii", "Bastille"),
    ("Royals", "Lorde"), ("Somebody That I Used to Know", "Gotye"), ("Lose Yourself", "Eminem"),
    ("HUMBLE.", "Kendrick Lamar"), ("God's Plan", "Drake"), ("Sunflower", "Post Malone"),
    ("Circles", "Post Malone"), ("Watermelon Sugar", "Harry Styles"), ("Kill Bill", "SZA"),
    ("Cruel Summer", "Taylor Swift"), ("Espresso", "Sabrina Carpenter"), ("Die With A Smile", "Lady Gaga"),
    # Hindi / Punjabi
    ("Tum Hi Ho", "Arijit Singh"), ("Kesariya", "Arijit Singh"), ("Channa Mereya", "Arijit Singh"),
    ("Kal Ho Naa Ho", "Sonu Nigam"), ("Tujhe Dekha To", "Lata Mangeshkar"), ("Lag Ja Gale", "Lata Mangeshkar"),
    ("Pal Pal Dil Ke Paas", "Kishore Kumar"), ("Mere Sapno Ki Rani", "Kishore Kumar"),
    ("Kun Faya Kun", "A.R. Rahman"), ("Jai Ho", "A.R. Rahman"), ("Chaiyya Chaiyya", "Sukhwinder Singh"),
    ("Badtameez Dil", "Benny Dayal"), ("London Thumakda", "Labh Janjua"), ("Gallan Goodiyaan", "Yashita Sharma"),
    ("Tera Ban Jaunga", "Akhil Sachdeva"), ("Raataan Lambiyan", "Jubin Nautiyal"), ("Apna Time Aayega", "Ranveer Singh"),
    ("Brown Munde", "AP Dhillon"), ("Lover", "Diljit Dosanjh"), ("Excuses", "AP Dhillon"),
    ("Agar Tum Saath Ho", "Arijit Singh"), ("Ae Dil Hai Mushkil", "Arijit Singh"), ("Zinda", "Siddharth Mahadevan"),
    ("Kabira", "Tochi Raina"), ("Iktara", "Kavita Seth"),
    # devotional (part of an average Indian playlist)
    ("Om Jai Jagdish Hare", "Anuradha Paudwal"), ("Achyutam Keshavam", "Vikram Hazra"),
    # other languages
    ("Despacito", "Luis Fonsi"), ("Bailando", "Enrique Iglesias"), ("La Bicicleta", "Shakira"),
    ("Dynamite", "BTS"), ("Spring Day", "BTS"), ("Gangnam Style", "PSY"), ("Pink Venom", "BLACKPINK"),
    ("Tití Me Preguntó", "Bad Bunny"), ("Calm Down", "Rema"), ("Je te laisserai des mots", "Patrick Watson"),
    ("La Vie en rose", "Édith Piaf"), ("Volare", "Gipsy Kings"), ("Bella ciao", "Manu Pilas"),
    # folk / acoustic / older
    ("The Sound of Silence", "Simon & Garfunkel"), ("Fast Car", "Tracy Chapman"), ("Jolene", "Dolly Parton"),
    ("Hallelujah", "Jeff Buckley"), ("Fly Me to the Moon", "Frank Sinatra"), ("Stand by Me", "Ben E. King"),
    ("Can't Help Falling in Love", "Elvis Presley"), ("What a Wonderful World", "Louis Armstrong"),
]

if __name__ == "__main__":
    emotion.load()
    vecs = []
    for i, (t, a) in enumerate(SONGS, 1):
        v, _ = song_vector(t, a)
        if v is not None:
            vecs.append(v)
        print(f"  {i}/{len(SONGS)} {t} - {a}: {'ok' if v is not None else 'skipped'}")
    base = profile(vecs, [1] * len(vecs))
    json.dump({"profile": emotion.to_dict(base), "n_songs": len(vecs)}, open("data/baseline.json", "w"), indent=1)
    print(f"\nAverage playlist ({len(vecs)} songs):")
    for m, v in sorted(zip(MOODS, base), key=lambda x: -x[1]):
        print(f"  {m:<11} {v * 100:4.0f}%")
