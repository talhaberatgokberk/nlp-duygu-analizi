"""
NLP Duygu Analizi: musteri yorumlarini TF-IDF ile vektorlestirip
SVM ve Random Forest ile pozitif / negatif siniflandirma.

Calistirma:
    python scripts/duygu_analizi.py                      # ornek veriyle
    python scripts/duygu_analizi.py veri/kendi_veri.csv  # kendi verinle ("yorum","etiket" kolonlari)
    python scripts/duygu_analizi.py veri/gercek_urun_yorumlari.csv 10000   # sinif basina en fazla 10000 yorum

Gerekli:  pip install pandas scikit-learn matplotlib seaborn   (nltk istege bagli)
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

KOK = Path(__file__).resolve().parent.parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 1) Veri
yol = Path(sys.argv[1]) if len(sys.argv) > 1 else KOK / "veri" / "ornek_yorumlar.csv"
MAX_SINIF = int(sys.argv[2]) if len(sys.argv) > 2 else 10000      # sinif basina en fazla kac yorum (buyuk veri icin)
df = pd.read_parquet(yol) if yol.suffix == ".parquet" else pd.read_csv(yol)
# Kolon adlarini otomatik tani: yorum/sentence/text ve etiket/sentiment/label
metin_k = next(k for k in ("yorum", "sentence", "text") if k in df.columns)
etiket_k = next(k for k in ("etiket", "sentiment", "label") if k in df.columns)
df = df.rename(columns={metin_k: "yorum", etiket_k: "etiket"})[["yorum", "etiket"]].dropna()
df["yorum"] = df.yorum.astype(str)
if pd.api.types.is_numeric_dtype(df.etiket):                       # 0/1 -> negatif/pozitif
    df["etiket"] = df.etiket.map({0: "negatif", 1: "pozitif"})
df = df.dropna()
# Siniflar dengesiz olabilir (ör. cok pozitif, az negatif): her siniftan esit sayida ornek al
df = pd.concat([g.sample(min(len(g), MAX_SINIF), random_state=42) for _, g in df.groupby("etiket")]).reset_index(drop=True)
print(f"Veri: {yol.name}  |  {len(df)} yorum")
print(df.etiket.value_counts().to_string(), "\n")

# ---------------------------------------------------------------- 2) On isleme
# Olumsuzluk ifadeleri (degmez, degil, hic, ...) anlami degistirdigi icin stopword listesinde YOK.
STOPWORDS = {"ve", "bir", "bu", "çok", "de", "da", "ile", "için", "gibi", "ama", "ben", "o", "şu",
             "mi", "mı", "mu", "mü", "ne", "en", "daha", "her", "ya", "ki", "ise", "olan", "oldu"}
try:  # nltk kuruluysa ve Turkce stopwords indirilmisse onu da ekle
    from nltk.corpus import stopwords as nltk_sw
    STOPWORDS |= set(nltk_sw.words("turkish")) - {"değil", "hiç", "değmez"}
except Exception:
    pass


def temizle(metin: str) -> str:
    metin = metin.replace("I", "ı").replace("İ", "i").lower()   # Turkce kucuk harf
    metin = metin.replace("\u0307", "")                          # i + birlesik nokta artigini temizle
    metin = re.sub(r"[^a-zçğıöşü\s]", " ", metin)                # noktalama ve rakamlari at
    kelimeler = [k for k in metin.split() if k not in STOPWORDS]
    return " ".join(kelimeler)


df["temiz"] = df.yorum.apply(temizle)
print("Ornek on isleme:\n ", df.yorum[0], "\n ->", df.temiz[0], "\n")

# ---------------------------------------------------------------- 3) Model
X, y = df.temiz, df.etiket
tfidf = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)  # kelime + ikili kelime
modeller = {
    "SVM (LinearSVC)": Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(C=1.0, random_state=42))]),
    "Random Forest": Pipeline([("tfidf", tfidf()), ("clf", RandomForestClassifier(n_estimators=300 if len(df) <= 5000 else 100, random_state=42, n_jobs=-1))]),
}

# Veri kucuk oldugu icin tek bir train/test ayrimi yerine 5 katli capraz dogrulama kullaniyoruz.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
fig, eksenler = plt.subplots(1, 2, figsize=(10, 4))
for ax, (ad, model) in zip(eksenler, modeller.items()):
    tahmin = cross_val_predict(model, X, y, cv=cv)
    print("=" * 60, f"\n{ad}  (5 katli capraz dogrulama)\n")
    print(classification_report(y, tahmin, digits=3))
    sns.heatmap(confusion_matrix(y, tahmin, labels=["negatif", "pozitif"]), annot=True, fmt="d",
                cmap="Blues", xticklabels=["negatif", "pozitif"], yticklabels=["negatif", "pozitif"], ax=ax)
    ax.set_title(ad); ax.set_xlabel("Tahmin"); ax.set_ylabel("Gercek")
plt.tight_layout(); plt.savefig(CIKTI / "karisiklik_matrisi.png", dpi=150)

# ---------------------------------------------------------------- 4) Hold-out testi (tek ayrim)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
svm = modeller["SVM (LinearSVC)"].fit(X_tr, y_tr)
print("=" * 60, f"\nHold-out dogrulugu (SVM, %25 test): {svm.score(X_te, y_te):.3f}  ({len(X_te)} test yorumu)\n")

# ---------------------------------------------------------------- 5) Model neye bakiyor?
svm_tum = modeller["SVM (LinearSVC)"].fit(X, y)
kelimeler = np.array(svm_tum.named_steps["tfidf"].get_feature_names_out())
agirlik = svm_tum.named_steps["clf"].coef_[0]          # pozitif sinif = "pozitif" (alfabetik 2. sinif)
print("Pozitife en cok katki yapan terimler:", ", ".join(kelimeler[np.argsort(agirlik)[-10:][::-1]]))
print("Negatife en cok katki yapan terimler:", ", ".join(kelimeler[np.argsort(agirlik)[:10]]), "\n")

# ---------------------------------------------------------------- 6) Yeni yorum tahmini
for yorum in ["Ürün harika, çok memnun kaldım", "Berbat, parasına değmez", "Kargo geç geldi ama ürün güzel"]:
    print(f"{yorum!r:45} -> {svm_tum.predict([temizle(yorum)])[0]}")
