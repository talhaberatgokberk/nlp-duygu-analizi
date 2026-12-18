"""
Gercek Turkce urun yorumu veri setini (~235 bin yorum) GitHub'dan indirip
veri/gercek_urun_yorumlari.csv olarak kaydeder.

Veri seti: "Turkish Product Reviews", lisans: CC BY-SA 4.0.
Kaynak: https://github.com/fthbrmnby/turkish-text-data  (HuggingFace: fthbrmnby/turkish_product_reviews)
Kolonlar: sentence (yorum), sentiment (0 = negatif, 1 = pozitif). ~220 bin pozitif, ~15 bin negatif yorum.

Ek kutuphane gerekmez (sadece pandas). Internet baglantisi gerekir.
Calistirma:  python scripts/gercek_veri_indir.py
"""
import io
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://raw.githubusercontent.com/fthbrmnby/turkish-text-data/master/reviews.tar.gz"
OUT = Path(__file__).resolve().parent.parent / "veri" / "gercek_urun_yorumlari.csv"

print("Indiriliyor:", URL)
with urllib.request.urlopen(URL, timeout=120) as r:
    veri = r.read()

satirlar = []
with tarfile.open(fileobj=io.BytesIO(veri), mode="r:gz") as tar:
    for uye, etiket in (("reviews.pos", 1), ("reviews.neg", 0)):
        dosya = next(m for m in tar.getmembers() if m.name.endswith(uye))
        for satir in tar.extractfile(dosya).read().decode("utf-8").splitlines():
            if satir.strip():
                satirlar.append((satir.strip(), etiket))

df = pd.DataFrame(satirlar, columns=["sentence", "sentiment"])
df.to_csv(OUT, index=False, encoding="utf-8-sig")
print(f"{len(df)} yorum kaydedildi -> {OUT}")
print(df.sentiment.value_counts().to_string())
