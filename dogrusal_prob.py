# dogrusal prob (linear probe): clip'e dokunmadan, ozelliklerinin ustune lojistik regresyon egitiyorum
# 1) butun egitim verisiyle
# 2) az veriyle (few-shot): sinif basina 1, 2, 4, 8, 16, 32 goruntu, her biri 10 farkli rastgele secimle
# C degeri her seferinde dogrulama kumesine gore seciliyor, test kumesine sadece en sonda bakiliyor
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from kutu_eslestirme import KUTU

C_DEGERLERI = [0.1, 0.3, 1, 3, 10, 30, 100]
K_DEGERLERI = [1, 2, 4, 8, 16, 32]
SEEDLER = range(10)

# karsilastirma icin, ayni test kumesinde (atik-siniflandirma-modeli reposundan)
YOLO_TEST = 0.8997
HOG_SVM_TEST = 0.7045


def egit_ve_sec(X, y, X_val, y_val):
    en_iyi = None
    for C in C_DEGERLERI:
        model = LogisticRegression(C=C, max_iter=3000)
        model.fit(X, y)
        dogruluk = accuracy_score(y_val, model.predict(X_val))
        if en_iyi is None or dogruluk > en_iyi[0]:
            en_iyi = (dogruluk, C, model)
    return en_iyi


def main():
    veri = np.load("ozellikler/clip_vitb32.npz")
    X_tr, y_tr = veri["X_train"], veri["y_train"]
    X_val, y_val = veri["X_val"], veri["y_val"]
    X_te, y_te = veri["X_test"], veri["y_test"]

    val_dogruluk, C, model = egit_ve_sec(X_tr, y_tr, X_val, y_val)
    tahmin = model.predict(X_te)
    tam = {
        "C": C,
        "val": round(val_dogruluk, 4),
        "test": round(accuracy_score(y_te, tahmin), 4),
        "test_5_bolme": round(accuracy_score([KUTU[s] for s in y_te], [KUTU[s] for s in tahmin]), 4),
    }
    print(f"butun egitim verisi ({len(y_tr)} goruntu): C={C}  val %{tam['val'] * 100:.2f}  "
          f"test %{tam['test'] * 100:.2f}  test (5 bolme) %{tam['test_5_bolme'] * 100:.2f}")

    siniflar = sorted(set(y_tr))
    az_veri = {}
    for k in K_DEGERLERI:
        sonuc = []
        for seed in SEEDLER:
            rastgele = np.random.default_rng(seed)
            secilen = np.concatenate([rastgele.choice(np.where(y_tr == s)[0], k, replace=False) for s in siniflar])
            _, _, m = egit_ve_sec(X_tr[secilen], y_tr[secilen], X_val, y_val)
            sonuc.append(accuracy_score(y_te, m.predict(X_te)))
        az_veri[k] = {"ortalama": round(float(np.mean(sonuc)), 4), "std": round(float(np.std(sonuc)), 4)}
        print(f"sinif basina {k:>2} goruntu: test %{np.mean(sonuc) * 100:.2f} (+-{np.std(sonuc) * 100:.2f})")

    with open("sonuclar/dogrusal_prob.json", "w", encoding="utf-8") as f:
        json.dump({"tam_veri": tam, "az_veri": az_veri}, f, indent=2)

    sifir = json.load(open("sonuclar/sifir_atis.json", encoding="utf-8"))["sablon toplulugu (en)"]["test"]

    plt.figure(figsize=(8, 4.5))
    ort = [az_veri[k]["ortalama"] * 100 for k in K_DEGERLERI]
    std = [az_veri[k]["std"] * 100 for k in K_DEGERLERI]
    plt.errorbar(K_DEGERLERI, ort, yerr=std, marker="o", capsize=3, label="CLIP + lojistik regresyon")
    plt.axhline(tam["test"] * 100, color="tab:blue", linestyle=":", label=f"CLIP + LR, butun veri ({len(y_tr)})")
    plt.axhline(sifir * 100, color="tab:green", linestyle="--", label="CLIP sifir atis (egitim yok)")
    plt.axhline(YOLO_TEST * 100, color="tab:red", linestyle="--", label="YOLOv8n-cls ince ayar, butun veri")
    plt.axhline(HOG_SVM_TEST * 100, color="gray", linestyle="--", label="HOG + SVM, butun veri")
    plt.xscale("log", base=2)
    plt.xticks(K_DEGERLERI, [str(k) for k in K_DEGERLERI])
    plt.xlabel("Sinif basina egitim goruntusu")
    plt.ylabel("Test dogrulugu (%)")
    plt.title("TrashNet test kumesi (379 goruntu)")
    plt.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig("sonuclar/az_veri_grafigi.png", dpi=120)


if __name__ == "__main__":
    main()
