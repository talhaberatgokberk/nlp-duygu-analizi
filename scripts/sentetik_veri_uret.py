"""
Kodu uctan uca denemek icin SENTETIK (sablonlardan uretilmis) Turkce yorum verisi uretir.
Gercek musteri yorumu degildir. Sonuclar gercek dunya performansini gostermez.
Calistirma:  python scripts/sentetik_veri_uret.py
"""
import random
from pathlib import Path
import pandas as pd

random.seed(7)
N = 1200
isimler = ["ürün", "telefon", "kulaklık", "ayakkabı", "kargo", "paketleme", "satıcı", "kumaş", "ekran",
           "pil", "blender", "kitap", "laptop", "montaj", "müşteri hizmetleri", "tasarım", "ses kalitesi"]
poz = ["çok kaliteli", "harika", "mükemmel", "gayet iyi", "sağlam", "şık", "kullanışlı", "hızlı",
       "beklediğimden iyi", "çok başarılı", "tam istediğim gibi", "sorunsuz"]
neg = ["çok kalitesiz", "berbat", "rezalet", "kırılgan", "çirkin", "kullanışsız", "çok yavaş",
       "beklediğimden kötü", "çok başarısız", "tam bir hayal kırıklığı", "bozuk"]
olumsuzlama_poz = ["kötü değil", "fena değil", "sorun çıkarmadı", "hiç şikayetim yok"]   # olumsuzlama ama pozitif
olumsuzlama_neg = ["iyi değil", "hiç beklediğim gibi değil", "memnun etmedi", "kalite yok"]
poz_son = ["Tavsiye ederim.", "Memnun kaldım.", "Tekrar alırım.", "Çok beğendim.", "Teşekkürler.", ""]
neg_son = ["Tavsiye etmem.", "Pişmanım.", "Bir daha almam.", "Hiç memnun kalmadım.", "İade ediyorum.", ""]
giris = ["", "", "Siparişimi geçen hafta verdim. ", "Bir aydır kullanıyorum. ", "Hediye olarak aldım. ", "Fiyatına bakınca "]

rows = []
while len(rows) < N:
    e = random.choice(["pozitif", "negatif"])
    a, b = random.sample(isimler, 2)
    tip = random.choice(["düz", "düz", "olumsuzlama", "ama"])
    if tip == "düz":
        s = f"{a} {random.choice(poz if e == 'pozitif' else neg)}. {random.choice(poz_son if e == 'pozitif' else neg_son)}"
    elif tip == "olumsuzlama":
        s = f"{a} {random.choice(olumsuzlama_poz if e == 'pozitif' else olumsuzlama_neg)}. {random.choice(poz_son if e == 'pozitif' else neg_son)}"
    else:  # "ama" sonrasi cumle duyguyu belirler
        once, sonra = (neg, poz) if e == "pozitif" else (poz, neg)
        s = f"{a} {random.choice(once)} ama {b} {random.choice(sonra)}. {random.choice(poz_son if e == 'pozitif' else neg_son)}"
    s = (random.choice(giris) + s).strip()
    s = s[0].upper() + s[1:]
    if random.random() < 0.06:                                   # %6 etiket gurultusu (insan hatasi benzetimi)
        e = "negatif" if e == "pozitif" else "pozitif"
    rows.append((s, e))

df = pd.DataFrame(rows, columns=["yorum", "etiket"]).drop_duplicates("yorum")
yol = Path(__file__).resolve().parent.parent / "veri" / "sentetik_yorumlar.csv"
df.to_csv(yol, index=False, encoding="utf-8-sig")
print(len(df), "yorum ->", yol.name, "\n", df.etiket.value_counts().to_string())
