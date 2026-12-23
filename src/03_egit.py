"""ResNet18 tekli/füzyon modelleri. Kullanım: 03_egit.py [--deneme] [--eps-sec] [--ent-sec] [--tohum N]

Adaptive : yalnızca çapraz entropi ile eğitilir (ağırlıklar RGB kolunda toplandı, bkz. rapor 3.6).
AdaptiveE ve ikili kombinasyonlar: kayıp = CE - lambda * H(a); H, örneğin füzyon ağırlıklarının
entropisidir (ln n'e bölünmüş, [0,1]). lambda doğrulama kümesinde seçilir (--ent-sec -> results/ent.json).
"""
import argparse, time
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18
from ortak import *

ap = argparse.ArgumentParser()
ap.add_argument("--deneme", action="store_true")
ap.add_argument("--eps-sec", action="store_true")
ap.add_argument("--ent-sec", action="store_true")
ap.add_argument("--tohum", type=int, default=42)
ap.add_argument("--epoch", type=int, default=30)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--yalniz", default="")
ap.add_argument("--gorev", default="ikili,coklu")
A = ap.parse_args()
D = torch.device("cuda")
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")

KOSU = [  # ad, temsiller, füzyon
    ("RGB", "R", "tekli"), ("GAF", "G", "tekli"), ("RP", "P", "tekli"),
    ("Concat", "RGP", "concat"), ("Equal", "RGP", "esit"), ("Adaptive", "RGP", "adaptif"),
    ("AdaptiveE", "RGP", "adaptif"),
    ("RGB+GAF", "RG", "adaptif"), ("RGB+RP", "RP", "adaptif"), ("GAF+RP", "GP", "adaptif")]


def kol():
    r = resnet18(weights=None)
    r.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    r.maxpool = nn.Identity()
    r.fc = nn.Linear(512, 32)
    return r


class Model(nn.Module):
    def __init__(s, n, fuzyon, c):
        super().__init__()
        s.kollar, s.f = nn.ModuleList(kol() for _ in range(n)), fuzyon
        if fuzyon == "adaptif":
            s.kapi = nn.Sequential(nn.Linear(32 * n, 32), nn.ReLU(), nn.Linear(32, n))
        s.son = nn.Linear(32 * n if fuzyon == "concat" else 32, c)

    def forward(s, g):
        v = [k(x) for k, x in zip(s.kollar, g)]
        a = None
        if s.f == "tekli":
            h = v[0]
        elif s.f == "concat":
            h = torch.cat(v, 1)
        elif s.f == "esit":
            h = torch.stack(v, 1).mean(1)
        else:
            a = torch.softmax(s.kapi(torch.cat(v, 1)), 1)
            h = (torch.stack(v, 1) * a[..., None]).sum(1)
        return s.son(h), a


def goruntu(x, tem, eps):
    return [(rgb(x) if t == "R" else gaf(x) if t == "G" else rp(x, eps)) for t in tem]


def tahmin(md, X, tem, eps, b=512):
    md.eval(); P, W = [], []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(X), b):
            o, a = md(goruntu(X[i:i + b], tem, eps))
            P.append(o.argmax(1)); W.append(a.float() if a is not None else o.new_zeros(len(o), 0).float())
    return torch.cat(P).cpu().numpy(), torch.cat(W).cpu().numpy()


def egit(tem, fuzyon, gorev, eps, epoch, tohum, adim=None, ent=0.0):
    torch.manual_seed(tohum); np.random.seed(tohum)
    y, adlar = etiket(m, gorev); yt = torch.tensor(y, device=D)
    md = Model(len(tem), fuzyon, len(adlar)).to(D)
    op = torch.optim.Adam(md.parameters(), 1e-3, fused=True)
    kayip, sc = nn.CrossEntropyLoss(), torch.amp.GradScaler("cuda", enabled=False)
    e = torch.tensor(np.flatnonzero(K == 0), device=D)
    en, sak, gecmis, t0 = -1, None, [], time.time()
    for ep in range(epoch):
        md.train(); s = e[torch.randperm(len(e), device=D)]; top = torch.zeros((), device=D); n = 0
        for i in range(0, len(s) - 1, A.batch):
            j = s[i:i + A.batch]
            if len(j) < 2: break
            with torch.autocast("cuda", torch.bfloat16):
                o, a = md(goruntu(XT[j], tem, eps))
                L = kayip(o, yt[j])
                T = L if not ent else L + ent * (a.float() * a.float().clamp_min(1e-8).log()).sum(1).mean() / np.log(len(tem))
            op.zero_grad(set_to_none=True); sc.scale(T).backward(); sc.step(op); sc.update()
            top += L.detach(); n += 1
            if adim and n == adim: break
        if adim: break
        p, aw = tahmin(md, XT[KT == 1], tem, eps)
        r = metrikler(y[K == 1], p, adlar)
        gecmis.append(dict(epoch=ep + 1, kayip=top.item() / n, dog_macro_f1=r["macro_f1"], dog_acc=r["accuracy"],
                           dog_agirlik=aw.mean(0).tolist()))
        if r["macro_f1"] > en:
            en, sak, enep = r["macro_f1"], {a: b.detach().clone() for a, b in md.state_dict().items()}, ep + 1
    torch.cuda.synchronize()
    sure = time.time() - t0
    if adim: return sure / adim
    md.load_state_dict(sak)
    return md, y, adlar, dict(en_iyi_epoch=enep, dogrulama_macro_f1=en, gecmis=gecmis, egitim_sn=sure,
                              parametre=sum(q.numel() for q in md.parameters()))


X, m = yukle()
K = m.kume.to_numpy(); XT = torch.tensor(X, device=D); KT = torch.tensor(K, device=D)

if A.deneme:
    # pyts ile doğruluk denetimi: tek özellikte formüller birebir aynı olmalı
    import ortak
    from pyts.image import GramianAngularField, RecurrencePlot
    yedek, ortak.GRUP = ortak.GRUP, np.array([0, 1, 2])
    q = X[:200][:, :, [3, 25, 50]]
    a, b = gaf(torch.tensor(q)).numpy(), rp(torch.tensor(q).double(), 0.1).numpy()
    for c in range(3):
        g = GramianAngularField(sample_range=None).transform(2 * q[:, :, c].astype(float) - 1)
        r = RecurrencePlot(threshold=0.1).transform(q[:, :, c].astype(float))
        print("pyts farkı: GAF maks", np.abs(g - a[:, c]).max(), "| RP farklı piksel oranı", (r != b[:, c]).mean())
    ortak.GRUP = yedek
    n = int((K == 0).sum())
    for ad, tem, f in (KOSU[0], KOSU[1], KOSU[5]):
        for A.batch in (32,):
            egit(tem, f, "coklu", 0.1, 1, 0, 30)
            s = egit(tem, f, "coklu", 0.1, 1, 0, 150)
            print(f"{ad:9s} batch {A.batch}: {s * 1000:.1f} ms/adım -> epoch {s * n / A.batch:.0f} sn")
    print("GPU bellek GB", torch.cuda.max_memory_allocated() / 1e9)
    raise SystemExit

if A.eps_sec:
    r = {}
    for eps in (0.05, 0.10, 0.20):
        _, _, _, b = egit("P", "tekli", "coklu", eps, 6, 42)
        r[eps] = b["dogrulama_macro_f1"]; print("eps", eps, r[eps], round(b["egitim_sn"]))
    kaydet("../eps", dict(adaylar={str(a): b for a, b in r.items()}, secilen=max(r, key=r.get)))
    raise SystemExit

eps = json.load(open(os.path.join(SONUC, "eps.json")))["secilen"]

if A.ent_sec:
    r = {}
    for e in (0.01, 0.03, 0.10):
        _, _, _, b = egit("RGP", "adaptif", "coklu", eps, 4, 42, ent=e)
        r[e] = dict(dogrulama_macro_f1=b["dogrulama_macro_f1"], gecmis=b["gecmis"])
        print("ent", e, round(r[e]["dogrulama_macro_f1"], 4), [[round(v, 3) for v in q["dog_agirlik"]] for q in b["gecmis"]], round(b["egitim_sn"]), "sn")
    kaydet("../ent", dict(adaylar={str(a): b for a, b in r.items()}, secilen=max(r, key=lambda q: r[q]["dogrulama_macro_f1"])))
    raise SystemExit

for ad, tem, f in KOSU:
    for gorev in A.gorev.split(","):
        isim = f"{gorev}_{ad}_t{A.tohum}"
        if (A.yalniz and ad not in A.yalniz.split(",")) or os.path.exists(os.path.join(SONUC, "kosular", isim + ".json")):
            continue
        ent = json.load(open(os.path.join(SONUC, "ent.json")))["secilen"] if f == "adaptif" and ad != "Adaptive" else 0.0
        md, y, adlar, b = egit(tem, f, gorev, eps, A.epoch, A.tohum, ent=ent)
        Xs = XT[KT == 2]
        tahmin(md, Xs, tem, eps); torch.cuda.synchronize()
        t = time.time(); goruntu(Xs, tem, eps); torch.cuda.synchronize(); td = time.time() - t
        t = time.time(); p, w = tahmin(md, Xs, tem, eps); tt = time.time() - t
        r = metrikler(y[K == 2], p, adlar)
        if w.shape[1]:
            alt = m.sinif.to_numpy()[K == 2]
            r["agirlik"] = {c: dict(zip(tem, w[alt == c].mean(0).tolist())) for c in SINIFLAR}
        r.update(b, model=ad, gorev=gorev, tohum=A.tohum, eps=eps, ent=ent, batch=A.batch, tahmin_sn=tt, donusum_sn=td, pencere=len(p))
        os.makedirs(os.path.join(SONUC, "tahmin"), exist_ok=True)
        np.savez_compressed(os.path.join(SONUC, "tahmin", isim + ".npz"), p=p, w=w, y=y[K == 2])
        if A.tohum == 42 and ad.startswith("Adaptive"):
            torch.save(md.state_dict(), os.path.join(SONUC, isim + ".pt"))
        kaydet(isim, r)
        print(time.strftime("%H:%M"), isim, {a: round(r[a], 4) for a in ("dogrulama_macro_f1", "accuracy", "macro_f1", "fpr")},
              "epoch", b["en_iyi_epoch"], f"{b['egitim_sn']:.0f} sn", {a: round(v["f1"], 2) for a, v in r["sinif"].items()})
