# CLIP ile Sıfır Atış Atık Sınıflandırma

*Zero-shot and few-shot waste classification with OpenAI CLIP (ViT-B/32) on TrashNet, on the same test split as my fine-tuned YOLOv8n-cls model. Zero-shot CLIP reaches 71.77% with no training; a logistic regression on frozen CLIP features reaches 89.45%, close to the fine-tuned YOLO (89.97%). Turkish prompts collapse to 24%.*

[Atık sınıflandırma modelimde](https://github.com/UBKc/atik-siniflandirma-modeli) YOLOv8n-cls'i 1.769 fotoğrafla ince ayar yaparak eğitmiştim. Bu projede şunu merak ettim: hiç eğitim yapmadan ya da çok az fotoğrafla ne kadar yaklaşılabilir? Ayvos stajında OpenCLIP üzerine araştırma yapmıştım, bunu gerçek bir veri setinde denemek için iyi bir fırsattı.

Bütün denemeler aynı test kümesinde (379 görüntü). Veri bölmesi atık modeliyle birebir aynı (`veri_hazirla.py`, seed 42), bu yüzden sonuçlar doğrudan karşılaştırılabilir.

![az veri grafiği](sonuclar/az_veri_grafigi.png)

## Sonuçlar

| Yöntem | Eğitim verisi | Test (6 sınıf) | Test (kutudaki 5 bölme) |
|---|---|---|---|
| HOG + renk histogramı + SVM | 1.769 | %70,45 | %73,09 |
| **CLIP sıfır atış**, şablon topluluğu (en) | yok | **%71,77** | %78,10 |
| CLIP sıfır atış, tek şablon (en) | yok | %71,24 | %76,78 |
| CLIP sıfır atış, tek şablon (tr) | yok | %24,01 | %25,07 |
| CLIP + lojistik regresyon | sınıf başına 32 (192) | %85,30 ± 1,24 | - |
| **CLIP + lojistik regresyon** | 1.769 | **%89,45** | %91,29 |
| YOLOv8n-cls ince ayar | 1.769 | %89,97 | %91,56 |

HOG + SVM ve YOLO satırları [atik-siniflandirma-modeli](https://github.com/UBKc/atik-siniflandirma-modeli) reposundan.

### Az veriyle (10 farklı rastgele seçimin ortalaması)

| Sınıf başına görüntü | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Test doğruluğu (%) | 47,52 ± 6,28 | 58,23 ± 5,79 | 67,97 ± 5,18 | 72,93 ± 3,79 | 80,21 ± 1,60 | 85,30 ± 1,24 |

## Çıkardığım sonuçlar

- **Hiç eğitim olmadan CLIP, bütün veriyle eğitilmiş HOG + SVM kadar iyi.** Sadece "a photo of glass" gibi metinler yazılıyor, model fotoğrafa en çok benzeyen metni seçiyor.
- **Sınıf başına 1-4 fotoğrafla eğitmek sıfır atıştan kötü.** Sıfır atışı ancak 8 fotoğraftan sonra geçiyor. Çok az örnekte metinden gelen bilgi daha değerli.
- **CLIP'in özelliklerine sadece lojistik regresyon eklemek, YOLO'yu ince ayarla eğitmeye çok yakın sonuç veriyor** (%89,45 ve %89,97). Lojistik regresyonun eğitimi işlemcide birkaç saniye sürüyor. Ama CLIP ViT-B/32 modeli 350 MB, YOLOv8n-cls 3 MB. Raspberry Pi için hâlâ YOLO daha mantıklı.
- **Türkçe metinler çalışmıyor.** CLIP İngilizce metinlerle eğitildiği için Türkçe şablonda neredeyse her şeyi plastik tahmin etti (73 plastiğin 72'si doğru, ama camda %12, metalde %15, kağıt ve çöpte %0). "plastik" kelimesi İngilizcedeki "plastic"e en çok benzeyen kelime olduğu için hepsini kendine çekiyor.
- **Sıfır atışta en zayıf sınıf çöp** (%15). "trash" kelimesi çok genel, test kümesindeki 20 çöp görüntüsünün 8'i kağıt, 6'sı plastik tahmin edildi. Camın 16'sı plastik sanıldı, bu YOLO modelinde de en çok yapılan hataydı.
- Birkaç şablonun ortalamasını almak tek şablona göre küçük bir fark yaptı (%71,24'ten %71,77'ye).

## Yaptığım hatalar

- **İlk yayınladığım rakamlar başka bir bilgisayarda alınmıştı ve tekrar çalıştırınca birebir çıkmadı.** Kendi bilgisayarımda aynı betikleri işlemcide yeniden çalıştırdığımda CLIP özellikleri çok küçük farklarla çıktı. Bu fark, bütün veriyle eğitimde doğrulama kümesinde neredeyse eşit olan iki C değeri arasındaki seçimi 10'dan 30'a çevirdi. Test doğruluğu %88,92'den %89,45'e çıktı. Az veri sonuçları en fazla 0,1 puan değişti, sıfır atış sonuçları hiç değişmedi. Tablodaki rakamlar artık bu bilgisayardaki çalıştırmadan geliyor.

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `veri_hazirla.py` | TrashNet'i eğitim / doğrulama / test olarak ayırıyor (atık modeliyle aynı) |
| `ozellik_cikar.py` | bütün görüntülerin CLIP özelliklerini bir kere çıkarıp kaydediyor |
| `sifir_atis.py` | metin şablonlarıyla sıfır atış sınıflandırma |
| `dogrusal_prob.py` | CLIP özellikleri üstüne lojistik regresyon, bütün veri ve az veri denemeleri, grafik |
| `kutu_eslestirme.py` | 6 sınıfı kutudaki 5 bölmeye eşleme |
| `sonuclar/` | json sonuçlar ve grafik |

## Çalıştırma

```
pip install -r requirements.txt
python veri_hazirla.py ham/dataset-resized
python ozellik_cikar.py ViT-B-32.pt
python sifir_atis.py ViT-B-32.pt
python dogrusal_prob.py
```

`ViT-B-32.pt` OpenAI'ın yayınladığı CLIP ağırlığı. `clip` paketi bu dosyayı ilk çalıştırmada kendisi de indirebiliyor (`clip.load("ViT-B/32")`). TrashNet'in `data/dataset-resized.zip` dosyası ([github.com/garythung/trashnet](https://github.com/garythung/trashnet)) `ham/` klasörüne açılmalı.

Özellik çıkarma işlemcide 2.527 görüntü için yaklaşık 2 dakika sürdü. Sonraki adımlar birkaç saniye.

## Kaynaklar

- Radford vd., *Learning Transferable Visual Models From Natural Language Supervision*, 2021 (CLIP)
- TrashNet: Gary Thung ve Mindy Yang, Stanford (MIT lisansı)

## Lisans

Kod MIT. TrashNet ve OpenAI'ın CLIP kodu ile ağırlıkları da MIT lisanslı; veri seti ve ağırlık dosyası repoya eklenmedi.
