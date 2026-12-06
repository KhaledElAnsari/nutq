#!/usr/bin/env python3
"""Reference phonemes from piper-tts 1.8.0 (what Piper itself does with this voice), for checking the browser
port: writes g2p_corpus.json; check_g2p.mjs compares the JS output with it.

Each row has the text, Piper's tashkeel output, and the phonemes and phoneme ids per sentence both with tashkeel
(Piper's default for Arabic) and without (espeak only). Also: 300 lines of Kareem's own training transcripts
(espeak only: training ran espeak on the already-diacritized transcripts), and every single word.

    /opt/homebrew/Caskroom/miniforge/base/envs/kareem/bin/python make_g2p_corpus.py [--extra more.txt]
"""
import argparse
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.join(HERE, "..", "original")
TRAIN_URL = "https://raw.githubusercontent.com/AliMokhammad/arabicttstrain/master/dataset/metadata.csv"

SENTENCES = [
    # plain, diacritized
    "عَلِيٌّ حَسَنٌ.",
    "الطَّقْسُ اليَوْمَ مُشْمِسٌ، وَالسَّمَاءُ صَافِيَةٌ تَمَامًا.",
    "مَا هِيَ عَاصِمَةُ جُمْهُورِيَّةِ مِصْرَ العَرَبِيَّةِ؟",
    "قَرَأْتُ كِتَابًا رَائِعًا عَنْ تَارِيخِ الحَضَارَةِ العَرَبِيَّةِ.",
    "هَلْ يُمْكِنُكَ أَنْ تُرْشِدَنِي إِلَى أَقْرَبِ مَحَطَّةٍ لِلْقِطَارِ مِنْ فَضْلِكَ؟",
    "اجْتَمَعَ العُلَمَاءُ لِمُنَاقَشَةِ أَحْدَثِ الاكْتِشَافَاتِ فِي مَجَالِ الذَّكَاءِ الاصْطِنَاعِيِّ.",
    "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ",
    "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ",
    "إِنَّ مَعَ الْعُسْرِ يُسْرًا",
    "ذَهَبَ الطَّالِبُ إِلَى المَدْرَسَةِ صَبَاحًا، ثُمَّ عَادَ إِلَى البَيْتِ ظُهْرًا.",
    "ظَهَرَ الضَّوْءُ فِي الأُفُقِ البَعِيدِ!",
    "يَا أَيُّهَا النَّاسُ: اتَّقُوا رَبَّكُمْ.",
    "قَالَ: «العِلْمُ نُورٌ».",
    "قَالَ لِي (بِهُدُوءٍ): لَا تَقْلَقْ.",
    "الشَّمْسُ، وَالقَمَرُ، وَالنُّجُومُ؛ كُلُّهَا آيَاتٌ.",
    "هَلْ تَعْلَمُ؟ نَعَمْ! أَعْلَمُ...",
    "وُلِدَ فِي عَامِ ١٩٨٥ فِي مَدِينَةِ القَاهِرَةِ.",
    "وُلِدَ فِي عَامِ 1985 فِي مَدِينَةِ القَاهِرَةِ.",
    "اشْتَرَيْتُ ٣ كُتُبٍ وَ12 قَلَمًا.",
    "يَعْمَلُ مُهَنْدِسًا فِي شَرِكَةِ Google مُنْذُ سَنَوَاتٍ.",
    "ذَكَرَ المَرْجِعُ ذَلِكَ [12] فِي الفَصْلِ الأَوَّلِ.",
    "  مَسَافَاتٌ   زَائِدَةٌ   هُنَا  ",
    "سَطْرٌ أَوَّلُ\nسَطْرٌ ثَانٍ",
    "— بَدَأَ الحِوَارُ هَكَذَا —",
    "\"اقْتِبَاسٌ\" بَيْنَ عَلَامَتَيْنِ",
    "؟!",
    "...",
    "مَرْحَبًا",
    # common undiacritized text (espeak guesses vowels)
    "الطقس اليوم مشمس والسماء صافية تماما.",
    "ما هي عاصمة جمهورية مصر العربية؟",
    "يبلغ عدد سكان العالم حوالي ثمانية مليارات نسمة.",
    "اجتمع العلماء لمناقشة أحدث الاكتشافات في مجال الذكاء الاصطناعي.",
    # emphatics, pharyngeals, hamza forms, shadda, tanwin, alif maqsura, ta marbuta
    "صَبَرَ ضَابِطٌ طَيِّبٌ ظَالِمًا.",
    "عَيْنٌ، حَاءٌ، هَاءٌ، هَمْزَةٌ: ءَ أَ إِ ؤُ ئِ آ.",
    "مُسْتَشْفًى كَبِيرٌ، وَمَدْرَسَةٌ صَغِيرَةٌ، وَمَكْتَبَةٌ عَامَّةٌ.",
    "قَرَأَ القُرْآنَ بِتَرْتِيلٍ جَمِيلٍ.",
    "فَسَيَكْفِيكَهُمُ اللَّهُ وَهُوَ السَّمِيعُ الْعَلِيمُ",
    "وَالَّذِينَ آمَنُوا وَعَمِلُوا الصَّالِحَاتِ أُولَئِكَ أَصْحَابُ الْجَنَّةِ هُمْ فِيهَا خَالِدُونَ",
    "كَتَبَ الوَلَدُ الدَّرْسَ، وَقَرَأَتِ البِنْتُ القِصَّةَ.",
    "سَأُسَافِرُ غَدًا إِنْ شَاءَ اللَّهُ.",
    # Kareem-specific: shadda order as typed (vowel before shadda), «ال» after a prefix, ي/و with shadda
    "إِنَّ مُحَمَّدًا رَسُولُ اللَّهِ.",
    "فَالوَقْتُ ضَيِّقٌ، وَالكِتَابُ مُفِيدٌ.",
    "بِالسُّوقِ وَبِالوَقْتِ وَكَالشَّمْسِ وَلِلوَقْتِ.",
    "قَوِيٌّ وَعَدُوٌّ وَسَيِّدٌ.",
    "ذهب الولد الى المدرسة وقرأ الكتاب",
    "هل تعرف أين تقع محطة القطار؟ نعم، إنها قريبة.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", help="text file, one sentence per line")
    ap.add_argument("--train", type=int, default=300, help="training lines to include")
    ap.add_argument("--out", default=os.path.join(HERE, "g2p_corpus.json"))
    a = ap.parse_args()
    import piper
    from piper import PiperVoice

    v = PiperVoice.load(os.path.join(ORIG, "ar_JO-kareem-medium.onnx"))

    def run(text, tashkeel):
        v.use_tashkeel = tashkeel
        sents = v.phonemize(text)
        return {"phonemes": ["".join(s) for s in sents], "ids": [v.phonemes_to_ids(s) for s in sents]}

    sents = [(t, "test") for t in SENTENCES]
    if a.extra:
        sents += [(l.rstrip("\n"), "extra") for l in open(a.extra, encoding="utf-8") if l.strip()]
    train = urllib.request.urlopen(TRAIN_URL).read().decode("utf-8").splitlines()
    sents += [(l.split("|")[-1], "train") for l in train[: a.train]]

    v.use_tashkeel = True
    v.phonemize("مَرْحَبًا")  # load the diacritizer
    diac = v.tashkeel_diacritizier
    rows = []
    for t, kind in sents:
        row = {"text": t, "kind": kind, "espeak": run(t, False)}
        if kind != "train":
            row["tashkeel"] = diac(t.strip()) if t.strip() else ""
            row["piper"] = run(t, True)
            v.use_tashkeel = False
            row["words"] = {w: "|".join("".join(s) for s in v.phonemize(w)) for w in t.split() if w}
        rows.append(row)
    meta = {"piper_tts": getattr(piper, "__version__", "1.8.0"), "espeak_ng_commit": "724808c"}
    json.dump({"meta": meta, "rows": rows}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
