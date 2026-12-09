"""Train a multilingual emotion classifier via cross-lingual transfer.
English GoEmotions labels + multilingual embeddings -> works on ~100 languages.
Usage: python train_emotion_head.py   (takes ~10-25 min on a laptop, once)
"""
import pickle, numpy as np, torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score
from moods import MOODS, EMBED_MODEL, DEVOTION_SEEDS

device = "mps" if torch.backends.mps.is_available() else "cpu"
ds = load_dataset("google-research-datasets/go_emotions", "simplified")
names = ds["train"].features["labels"].feature.names
mood_list = list(MOODS)
label_to_mood = {l: mood_list.index(m) for m, ls in MOODS.items() for l in ls}


def prep(split, limit=None):
    X, Y = [], []
    for row in ds[split]:
        y = np.zeros(len(mood_list))
        for i in row["labels"]:
            if names[i] in label_to_mood:
                y[label_to_mood[names[i]]] = 1
        if y.any():                      # skip neutral-only sentences
            X.append(row["text"]); Y.append(y)
        if limit and len(X) >= limit:
            break
    return X, np.array(Y)


Xtr, Ytr = prep("train", limit=30000)
# add devotion examples (repeated so the classifier notices them)
dev = np.zeros(len(mood_list)); dev[mood_list.index("devotion")] = 1
seeds = DEVOTION_SEEDS * 8
Xtr += seeds; Ytr = np.vstack([Ytr, np.tile(dev, (len(seeds), 1))])
Xte, Yte = prep("test")
print(f"train {len(Xtr)}  test {len(Xte)}  device {device}")

enc = SentenceTransformer(EMBED_MODEL, device=device)
emb = lambda xs: enc.encode(["query: " + x for x in xs], batch_size=64, normalize_embeddings=True,
                            show_progress_bar=True)
Etr, Ete = emb(Xtr), emb(Xte)

clf = OneVsRestClassifier(LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced"))
clf.fit(Etr, Ytr)
pred = (clf.predict_proba(Ete) > 0.5).astype(int)
print("macro-F1 on English test:", round(f1_score(Yte, pred, average="macro"), 3))

# quick cross-lingual sanity check
tests = {"dil toot gaya, tere bina jeena mushkil hai": "heartbreak",
         "मैं तुमसे बहुत प्यार करता हूँ": "love",
         "estoy tan feliz hoy, vamos a bailar": "joy",
         "너무 보고 싶어, 돌아와 줘": "longing",
         "sankat kate mite sab peera, jo sumire hanumat balbeera": "devotion"}
p = clf.predict_proba(emb(list(tests)))
for (t, exp), row in zip(tests.items(), p):
    print(f"  {t[:35]:<36} -> {mood_list[row.argmax()]:<10} (expected {exp})")

pickle.dump(clf, open("data/emotion_head.pkl", "wb"))
print("Saved data/emotion_head.pkl")
