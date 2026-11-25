# sifir atis (zero-shot): hic egitim yok, her sinif icin bir metin yazip goruntuye en benzeyen metni seciyorum
# uc farkli metin seti deniyorum: tek ingilizce sablon, birkac ingilizce sablonun ortalamasi, turkce sablon
# kullanim: python sifir_atis.py ViT-B-32.pt
import json
import sys

import clip
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix

from kutu_eslestirme import KUTU

MODEL_YOLU = sys.argv[1] if len(sys.argv) > 1 else "ViT-B-32.pt"
SINIFLAR = ["cam", "cop", "kagit", "karton", "metal", "plastik"]  # klasor sirasi

INGILIZCE = {"cam": "glass", "cop": "trash", "kagit": "paper", "karton": "cardboard", "metal": "metal", "plastik": "plastic"}
TURKCE = {"cam": "cam", "cop": "çöp", "kagit": "kağıt", "karton": "karton", "metal": "metal", "plastik": "plastik"}

SABLONLAR_EN = [
    "a photo of {}.",
    "a photo of {} waste.",
    "a photo of a {} object.",
    "a close-up photo of {}.",
    "a photo of a piece of {}.",
    "a photo of {} garbage on a white background.",
]

DENEMELER = {
    "tek sablon (en)": (INGILIZCE, ["a photo of {}."]),
    "sablon toplulugu (en)": (INGILIZCE, SABLONLAR_EN),
    "tek sablon (tr)": (TURKCE, ["bir {} fotoğrafı."]),
}


def metin_ozellikleri(model, isimler, sablonlar):
    # her sinif icin butun sablonlarin ozelliklerinin ortalamasi
    agirliklar = []
    for sinif in SINIFLAR:
        metinler = clip.tokenize([s.format(isimler[sinif]) for s in sablonlar])
        with torch.no_grad():
            oz = model.encode_text(metinler).float()
        oz = oz / oz.norm(dim=-1, keepdim=True)
        ort = oz.mean(dim=0)
        agirliklar.append((ort / ort.norm()).numpy())
    return np.stack(agirliklar)


def main():
    veri = np.load("ozellikler/clip_vitb32.npz")
    model, _ = clip.load(MODEL_YOLU, device="cpu", jit=False)
    model.eval()

    sonuclar = {}
    for ad, (isimler, sablonlar) in DENEMELER.items():
        W = metin_ozellikleri(model, isimler, sablonlar)
        satir = {}
        for bolum in ["val", "test"]:
            X, y = veri[f"X_{bolum}"], veri[f"y_{bolum}"]
            tahmin = np.array(SINIFLAR)[(X @ W.T).argmax(axis=1)]
            satir[bolum] = round(accuracy_score(y, tahmin), 4)
            if bolum == "test":
                satir["test_5_bolme"] = round(accuracy_score([KUTU[s] for s in y], [KUTU[s] for s in tahmin]), 4)
                cm = confusion_matrix(y, tahmin, labels=SINIFLAR)
                satir["sinif_duyarlilik"] = {s: round(cm[i, i] / cm[i].sum(), 3) for i, s in enumerate(SINIFLAR)}
                satir["karisiklik_matrisi"] = cm.tolist()
        sonuclar[ad] = satir
        print(f"{ad:<24} val %{satir['val'] * 100:.2f}   test %{satir['test'] * 100:.2f}   "
              f"test (5 bolme) %{satir['test_5_bolme'] * 100:.2f}")

    with open("sonuclar/sifir_atis.json", "w", encoding="utf-8") as f:
        json.dump(sonuclar, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
