# NLP Duygu Analizi: Müşteri Yorumları

Müşteri yorumlarını **TF-IDF** ile vektörleştirip **SVM (LinearSVC)** ve **Random Forest** ile
pozitif / negatif olarak sınıflandıran bir metin sınıflandırma projesi.

## Sonuçlar

Projede üç veri kaynağı denendi. İlk ikisi **gerçek müşteri yorumu değildir**, sonuncusu gerçektir:

| Veri | Ne? | SVM doğruluğu (5 katlı çapraz doğrulama) | Random Forest |
|---|---|---|---|
| `veri/ornek_yorumlar.csv` | Elle yazılmış 70 yorum | yaklaşık %57 (veri çok küçük, rastgeleye yakın) | |
| `veri/sentetik_yorumlar.csv` | `scripts/sentetik_veri_uret.py` ile şablonlardan üretilmiş 1174 yorum (%6 etiket gürültüsü) | yaklaşık %90,5 | yaklaşık %91 |
| **Gerçek:** Türkçe e-ticaret ürün yorumları | 20.000 yorum (sınıf başına 10.000, dengelenmiş) | **%85,3** (F1 0,853) | **%83,0** (F1 0,830) |

**Sentetik veri sonuçları gerçek dünya performansı değildir.** Yorumlar sınırlı sayıda kalıptan üretildiği için model bu kalıpları kolayca öğrenir.
Etiketlerin %6'sı bilerek yanlış çevrildiği için ulaşılabilecek tavan yaklaşık %94'tür; ~%90-91 bu tavana yakındır.
Tam çıktı: `cikti/sonuclar_sentetik.txt`, karışıklık matrisi: `cikti/karisiklik_matrisi.png`.

### Gerçek veri sonuçları

Veri: **Turkish Product Reviews** (internetten toplanmış Türkçe ürün yorumları) (~235 bin yorum: 220.265 pozitif, 14.879 negatif; lisans CC BY-SA 4.0,
kaynak: [fthbrmnby/turkish-text-data](https://github.com/fthbrmnby/turkish-text-data)).
Sınıflar çok dengesiz olduğu için betik her sınıftan eşit sayıda (10.000) yorum örnekler. Bu yüzden doğruluk ile F1 neredeyse aynı çıkar.

| Model | Doğruluk | Precision | Recall | F1 |
|---|---|---|---|---|
| SVM (LinearSVC) | 0,853 | 0,853 | 0,853 | 0,853 |
| Random Forest (100 ağaç) | 0,830 | 0,830 | 0,830 | 0,830 |

- SVM hold-out testi (%25, 5000 yorum): doğruluk **0,848**, çapraz doğrulamayla tutarlı.
- Karışıklık matrisi (SVM): 10.000 negatiften 8.519'u, 10.000 pozitiften 8.540'ı doğru bulundu; iki yönde de benzer hata var (negatif→pozitif 1.481, pozitif→negatif 1.460).
- Pozitife en çok katkı yapan terimler: *mükemmel, harika, memnunum, ederim, tavsiye ederim, şık*. Negatife: *kötü, değil, iade, kalitesiz, tavsiye etmiyorum, beğenmedim*.
- Doğrusal model (SVM), Random Forest'tan daha iyi çıktı. Yüksek boyutlu, seyrek TF-IDF verisinde doğrusal modellerin güçlü olması beklenen bir durumdur.
- Sınırlama: "Kargo geç geldi ama ürün güzel" gibi karışık duygulu yorumlarda model tek bir sınıfa zorlanır (ikili sınıflandırma, nötr sınıf yok). Veri tek bir kaynaktan geldiği için başka sitelerin yorumlarında sonuç düşebilir.

Tam çıktı: `cikti/sonuclar_gercek.txt`, karışıklık matrisleri: `cikti/karisiklik_matrisi_gercek.png`.

## Gerçek veriyle çalıştırma

```bash
pip install -r requirements.txt
python scripts/gercek_veri_indir.py                                 # veri/gercek_urun_yorumlari.csv (ek kütüphane gerekmez)
python scripts/duygu_analizi.py veri/gercek_urun_yorumlari.csv 10000   # sınıf başına en fazla 10000 yorum
```

Not: Random Forest 5 katlı çapraz doğrulamada 20.000 yorum üzerinde tek çekirdekli makinede yaklaşık 10-12 dakika sürer, SVM ise 10-15 saniyede biter.
Colab'da da çalışır: `03-nlp-duygu-analizi` klasörünü yükleyip aynı üç komutu `!` ile çalıştırman yeterli.

İndirilen CSV büyük olduğu için `.gitignore` ile GitHub'a yüklenmez.

Kendi CSV'ni de kullanabilirsin: `yorum` ve `etiket` (pozitif/negatif), ya da `sentence` ve `sentiment` (0/1) kolonları yeterli.

## Akış

1. **Veri yükleme:** CSV okunur, sınıf dağılımı kontrol edilir.
2. **Ön işleme:** Türkçe'ye uygun küçük harfe çevirme (`I→ı`, `İ→i`), noktalama/rakam temizleme, stopword çıkarma.
   Olumsuzluk bildiren kelimeler (`değil`, `hiç`, `değmez`) bilerek stopword listesinde tutulmadı, çünkü duyguyu belirliyorlar.
3. **Vektörleştirme:** `TfidfVectorizer` (tek kelime + ikili kelime, `ngram_range=(1,2)`).
4. **Modeller:** `LinearSVC` ve `RandomForestClassifier`.
5. **Değerlendirme:** 5 katlı çapraz doğrulama, precision / recall / F1, karışıklık matrisi (`cikti/karisiklik_matrisi.png`),
   ayrıca tek seferlik hold-out testi.
6. **Yorumlama:** SVM katsayılarından pozitife / negatife en çok katkı yapan terimler yazdırılır
   (örnek veride: "iyi", "harika", "sorunsuz" / "kötü", "kalitesiz", "eksik").
7. **Yeni yorum tahmini:** Eğitilmiş modelle birkaç yeni cümle sınıflandırılır.

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt
python scripts/duygu_analizi.py
```

`nltk` isteğe bağlıdır. Kuruluysa ve Türkçe stopwords indirilmişse (`nltk.download("stopwords")`) listeye eklenir.
