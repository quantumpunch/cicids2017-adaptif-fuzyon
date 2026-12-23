"""Görüntü dönüşüm süresi: tüm test penceresi, GPU, 20 tekrarın medyanı (ms). Başka iş çalışmazken ölçülmelidir."""
import time, torch
from ortak import *
X, m = yukle(); x = torch.tensor(X[(m.kume == 2).to_numpy()], device="cuda")
eps = json.load(open(os.path.join(SONUC, "eps.json")))["secilen"]
F = dict(R=rgb, G=gaf, P=lambda q: rp(q, eps)); r = {}
for ad, t in (("RGB", "R"), ("GAF", "G"), ("RP", "P"), ("RGP", "RGP")):
    v = []
    for k in range(25):
        torch.cuda.synchronize(); a = time.perf_counter()
        for z in t: F[z](x)
        torch.cuda.synchronize(); v.append((time.perf_counter() - a) * 1000)
    r[ad] = float(np.median(v[5:]))
kaydet("../donusum", dict(pencere=len(x), ms=r, aygit=torch.cuda.get_device_name())); print(r)
