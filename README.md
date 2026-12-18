# NLP Duygu Analizi: Müşteri Yorumları

Türkçe müşteri yorumlarını TF-IDF ile vektörleştirip SVM (LinearSVC) ve Random Forest ile pozitif / negatif olarak sınıflandırdığım bir metin sınıflandırma projesi. Makine öğrenmesi dersinde öğrendiklerimi gerçek bir veri üzerinde denemek için yaptım.

## Sonuçlar

Üç farklı veriyle denedim. İlk ikisi gerçek müşteri yorumu değil, sonuncusu gerçek.

| Veri | Ne? | SVM doğruluğu (5 katlı çapraz doğrulama) | Random Forest |
|---|---|---|---|
| `veri/ornek_yorumlar.csv` | Elle yazdığım 70 yorum | ~%57 (veri çok az, rastgeleye yakın) | - |
| `veri/sentetik_yorumlar.csv` | `scripts/sentetik_veri_uret.py` ile şablonlardan ürettiğim 1174 yorum (%6 etiket gürültüsü) | ~%90,5 | ~%91 |
| **Gerçek:** Türkçe e-ticaret ürün yorumları | 20.000 yorum (her sınıftan 10.000, dengeli) | **%85,3** | **%83,0** |

Sentetik veri sonuçları gerçek performansı göstermez. Yorumlar sınırlı sayıda kalıptan üretildiği için model bu kalıpları kolayca öğreniyor. Etiketlerin %6'sını bilerek yanlış çevirdiğim için ulaşılabilecek en yüksek doğruluk yaklaşık %94, ~%90-91 de buna yakın bir sonuç.

Çıktılar: `cikti/sonuclar_sentetik.txt` ve `cikti/karisiklik_matrisi.png`.

### Gerçek veri sonuçları

Veri seti: **Turkish Product Reviews** (internetten toplanmış Türkçe ürün yorumları). Toplam ~235 bin yorum var (220.265 pozitif, 14.879 negatif). Lisansı CC BY-SA 4.0, kaynağı [fthbrmnby/turkish-text-data](https://github.com/fthbrmnby/turkish-text-data).

Sınıflar çok dengesiz olduğu için kod her sınıftan eşit sayıda (10.000) yorum seçiyor. Bu yüzden doğruluk ile F1 neredeyse aynı çıkıyor.

| Model | Doğruluk | Precision | Recall | F1 |
|---|---|---|---|---|
| SVM (LinearSVC) | 0,853 | 0,853 | 0,853 | 0,853 |
| Random Forest (100 ağaç) | 0,830 | 0,830 | 0,830 | 0,830 |

- SVM için ayrıca %25'lik hold-out testi yaptım (5000 yorum): doğruluk 0,848, çapraz doğrulamayla tutarlı.
- SVM karışıklık matrisi: 10.000 negatiften 8.519'u, 10.000 pozitiften 8.540'ı doğru bulundu. Hata iki yönde de benzer (negatif→pozitif 1.481, pozitif→negatif 1.460).
- Pozitife en çok katkı yapan terimler: *mükemmel, harika, memnunum, ederim, tavsiye ederim, şık*. Negatife en çok katkı yapanlar: *kötü, değil, iade, kalitesiz, tavsiye etmiyorum, beğenmedim*.
- SVM, Random Forest'tan daha iyi çıktı. TF-IDF çok boyutlu ve seyrek bir veri üretiyor, doğrusal modeller bu tür veride genelde iyi çalışıyor.
- Sınırlamalar: "Kargo geç geldi ama ürün güzel" gibi karışık duygulu yorumlarda model tek bir sınıfa zorlanıyor (ikili sınıflandırma, nötr sınıf yok). Veri tek bir kaynaktan geldiği için başka sitelerin yorumlarında sonuç düşebilir.

Çıktılar: `cikti/sonuclar_gercek.txt` ve `cikti/karisiklik_matrisi_gercek.png`.

## Gerçek veriyle çalıştırma

```bash
pip install -r requirements.txt
python scripts/gercek_veri_indir.py                                    # veri/gercek_urun_yorumlari.csv dosyasını indirir
python scripts/duygu_analizi.py veri/gercek_urun_yorumlari.csv 10000   # sınıf başına en fazla 10000 yorum
```

## Akış

1. **Veri yükleme:** CSV okunur, sınıf dağılımına bakılır.
2. **Ön işleme:** Türkçe'ye uygun küçük harfe çevirme (`I→ı`, `İ→i`), noktalama ve rakam temizliği, stopword çıkarma. `değil`, `hiç`, `değmez` gibi olumsuzluk kelimelerini stopword listesinde bilerek tutmadım, çünkü duyguyu belirleyen kelimeler bunlar.
3. **Vektörleştirme:** `TfidfVectorizer`, tek kelime + ikili kelime (`ngram_range=(1,2)`).
4. **Modeller:** `LinearSVC` ve `RandomForestClassifier`.
5. **Değerlendirme:** 5 katlı çapraz doğrulama, precision / recall / F1, karışıklık matrisi (`cikti/karisiklik_matrisi.png`) ve tek seferlik hold-out testi.
6. **Yorumlama:** SVM katsayılarından pozitife ve negatife en çok katkı yapan terimler yazdırılır (örnek veride: "iyi", "harika", "sorunsuz" / "kötü", "kalitesiz", "eksik").
7. **Yeni yorum tahmini:** Eğitilen modelle birkaç yeni cümle sınıflandırılır.

## Kurulum ve çalıştırma

```bash
pip install -r requirements.txt
python scripts/duygu_analizi.py
```

`nltk` isteğe bağlı. Kuruluysa ve Türkçe stopwords indirilmişse (`nltk.download("stopwords")`) listeye eklenir.
