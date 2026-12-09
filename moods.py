EMBED_MODEL = "intfloat/multilingual-e5-base"   # ~100 languages
MOODS = {
    "heartbreak": ["sadness", "grief", "remorse", "disappointment"],
    "longing":    ["desire", "nervousness"],
    "love":       ["love", "caring", "admiration", "approval"],
    "joy":        ["joy", "amusement", "excitement"],
    "hope":       ["optimism", "relief", "gratitude"],
    "defiance":   ["anger", "annoyance", "disapproval", "pride"],
    "wonder":     ["curiosity", "surprise", "realization", "confusion"],
    "unease":     ["fear", "embarrassment", "disgust"],
    "devotion":   [],   # not in GoEmotions: trained from our own seed sentences
}
# how each mood reads in a sentence
MOOD_WORDS = {"heartbreak": "ache", "longing": "longing", "love": "tenderness", "joy": "giddy energy",
              "hope": "quiet hope", "defiance": "fight", "wonder": "wonder", "unease": "unease",
              "devotion": "devotion"}

# original example sentences for devotion (several languages/scripts)
DEVOTION_SEEDS = [
    "I bow my head before you, lord, and surrender everything", "your name is the only light in my darkness",
    "glory to the mother goddess who protects all her children", "I chant your name every morning at dawn",
    "with folded hands I pray at your feet", "oh lord of the mountains, destroyer of fear, I worship you",
    "the temple bells ring and my heart becomes still", "faith carries me when nothing else can",
    "I give my life to your service, merciful one", "bless this home and keep us on the righteous path",
    "the divine lives in every breath I take", "praise the almighty, giver of strength and wisdom",
    "my soul belongs to the one who created the stars", "grant me courage, devotion and a pure heart",
    "hail the mighty one, remover of all obstacles", "in your grace I find my peace",
    "मैं तेरे चरणों में शीश झुकाता हूँ", "हे प्रभु, मेरे सब दुख हर लो", "जय माता दी, सबकी रक्षा करो",
    "राम नाम ही सच्चा सहारा है", "भोले बाबा की जय, हर हर महादेव", "तेरी भक्ति में ही मेरा जीवन है",
    "प्रभु की कृपा से सब संकट दूर हो जाते हैं", "ॐ नमः शिवाय, मन को शांति मिले",
    "prabhu tere charno mein mera sab kuch arpan hai", "har har mahadev, bhole ki kripa bani rahe",
    "jai mata di, maiya sabke dukh harti hai", "ram naam japta rahu din raat",
    "mere bajrang bali, sankat mochan, raksha karo", "bhakti mein hi sukoon hai, prabhu ke darbar mein",
    "waheguru di mehar naal sab theek ho jaanda", "allah ki rehmat har dil par barse",
    "Señor, en tus manos pongo mi vida", "Dieu, guide mes pas sur le chemin de la lumière",
    "주님의 은혜로 오늘도 살아갑니다", "神よ、私の祈りを聞いてください",
]
