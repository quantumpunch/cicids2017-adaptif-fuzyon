"""Rapor 3.1: her sınıftan gerçek bir test penceresinin RGB, GAF ve RP görüntüsü."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from ortak import *

X, m = yukle()
eps = json.load(open(os.path.join(SONUC, "eps.json")))["secilen"] if os.path.exists(os.path.join(SONUC, "eps.json")) else 0.1
t = m[m.kume_ad == "test"]
# Sınıfın medyan penceresine en yakın gerçek pencere: elle seçim yapılmaz
sec = []
for s in SINIFLAR:
    i = t.index[t.sinif == s].to_numpy()
    q = X[i].reshape(len(i), -1)
    sec.append(i[np.abs(q - np.median(q, 0)).sum(1).argmin()])
x = torch.tensor(X[sec])
G = [rgb(x).numpy(), gaf(x).numpy(), rp(x, eps).numpy()]
fig, ax = plt.subplots(3, 7, figsize=(13, 6.2))
for j, i in enumerate(sec):
    for r, (ad, g) in enumerate(zip(("RGB", "GAF", "RP"), G)):
        a = ax[r, j]
        a.imshow(((g[j] + 1) / 2 if r == 1 else g[j]).transpose(1, 2, 0), interpolation="nearest")
        a.set_xticks([]); a.set_yticks([])
        if r == 0: a.set_title(f"{SINIFLAR[j]}\npencere {m.pencere_id[i]}", fontsize=10)
        if j == 0: a.set_ylabel(ad, fontsize=12)
fig.text(0.5, 0.01, f"Kanallar: R = hacim, G = zaman, B = bağlantı özellikleri. GAF [-1,1] aralığı [0,1]'e taşınmıştır. RP'de 1 = benzer (kanal parlak), eşik ε = {eps}.", ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.03, 1, 1))
os.makedirs(os.path.join(SONUC, "sekil"), exist_ok=True)
fig.savefig(os.path.join(SONUC, "sekil", "ornek_goruntuler.png"), dpi=200)
print(m.loc[sec, ["pencere_id", "alt", "saldiri_akis", "bas", "cift"]])
