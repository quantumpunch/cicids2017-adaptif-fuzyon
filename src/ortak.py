"""Ortak veri yükleme, görüntü dönüşümleri ve metrikler."""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI, SONUC = os.path.join(KOK, "data"), os.path.join(KOK, "results")
OZET = json.load(open(os.path.join(SONUC, "veri_ozeti.json"), encoding="utf-8"))
SINIFLAR, GRUP = OZET["siniflar"], np.array(OZET["grup"])


def yukle():
    X = np.load(os.path.join(VERI, "X.npy"))
    m = pd.read_parquet(os.path.join(VERI, "pencereler.parquet"))
    return X, m


def etiket(m, gorev):
    y = m.y.to_numpy()
    return ((y > 0).astype(np.int64), ["Normal", "Saldırı"]) if gorev == "ikili" else (y.astype(np.int64), SINIFLAR)


# --- Görüntü dönüşümleri: x (B, 32, F), değerler [0,1]; çıktı (B, 3, 32, 32) ---
# Üç yöntem de aynı 62 özelliği kullanır; kanallar R: hacim, G: zaman, B: bağlantı grubudur.
def rgb(x):
    """Satır = akış, sütun = gruptaki özellik, kalan sütunlar sıfır. [0,1]; kaydederken 255 ile çarpılır."""
    g = x.new_zeros(len(x), 3, 32, 32)
    for c in range(3):
        s = x[:, :, GRUP == c]
        g[:, c, :, : s.shape[2]] = s
    return g


def gaf(x):
    """GASF: cos(phi_i + phi_j), phi = arccos(2x-1); gruptaki özelliklerin GAF'larının ortalaması."""
    k = []
    for c in range(3):
        s = (2 * x[:, :, GRUP == c] - 1).clamp(-1, 1)
        t = (1 - s * s).clamp_min(0).sqrt()
        k.append((s @ s.transpose(1, 2) - t @ t.transpose(1, 2)) / s.shape[2])
    return (__import__("torch").stack(k, 1))


def rp(x, eps):
    """RP: gruptaki özellik vektörlerinin karesel ortalama uzaklığı <= eps ise 1. Tek özellikte |xi-xj| <= eps."""
    k = []
    for c in range(3):
        s = x[:, :, GRUP == c]
        kare = (s * s).sum(2)
        u = (kare[:, :, None] + kare[:, None] - 2 * s @ s.transpose(1, 2)).clamp_min(0) / s.shape[2]
        r = (u.sqrt() <= eps).float()
        r.diagonal(dim1=1, dim2=2).fill_(1)
        k.append(r)
    return __import__("torch").stack(k, 1)


def metrikler(y, p, adlar):
    P, R, F, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    n = y == 0
    sinif = precision_recall_fscore_support(y, p, labels=range(len(adlar)), zero_division=0)
    return dict(accuracy=accuracy_score(y, p), precision=P, recall=R, macro_f1=F,
                agirlikli_f1=f1_score(y, p, average="weighted", zero_division=0),
                fpr=float((p[n] != 0).mean()),  # normal pencerelerin saldırı sanılma oranı
                cm=confusion_matrix(y, p, labels=range(len(adlar))).tolist(),
                sinif={a: dict(precision=sinif[0][i], recall=sinif[1][i], f1=sinif[2][i], n=int(sinif[3][i]))
                       for i, a in enumerate(adlar)})


def kaydet(ad, d):
    yol = os.path.join(SONUC, "kosular", ad + ".json")
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    json.dump(d, open(yol + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    os.replace(yol + ".tmp", yol)
