# veri setindeki butun goruntulerin clip goruntu ozelliklerini (embedding) bir kere cikarip kaydediyor
# sonraki adimlar (sifir atis, dogrusal prob) hep bu dosyayi kullaniyor, model tekrar calismiyor
# kullanim: python ozellik_cikar.py ViT-B-32.pt
import sys
import time
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image

MODEL_YOLU = sys.argv[1] if len(sys.argv) > 1 else "ViT-B-32.pt"
VERI = Path("veri")


def main():
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    model, on_isleme = clip.load(MODEL_YOLU, device=cihaz, jit=False)
    model.eval()

    kayit = {}
    baslangic = time.time()
    for bolum in ["train", "val", "test"]:
        dosyalar = sorted((VERI / bolum).glob("*/*.jpg"))
        ozellikler = []
        # 32'lik gruplar halinde
        for i in range(0, len(dosyalar), 32):
            grup = torch.stack([on_isleme(Image.open(f).convert("RGB")) for f in dosyalar[i:i + 32]]).to(cihaz)
            with torch.no_grad():
                oz = model.encode_image(grup).float()
            ozellikler.append((oz / oz.norm(dim=-1, keepdim=True)).cpu().numpy())
        kayit[f"X_{bolum}"] = np.concatenate(ozellikler)
        kayit[f"y_{bolum}"] = np.array([f.parent.name for f in dosyalar])
        print(f"{bolum}: {len(dosyalar)} goruntu")

    Path("ozellikler").mkdir(exist_ok=True)
    np.savez("ozellikler/clip_vitb32.npz", **kayit)
    print(f"sure: {time.time() - baslangic:.0f} sn ({cihaz})")


if __name__ == "__main__":
    main()
