"""Rapor şekilleri: veri akışı, dönüşüm örnekleri, adaptif füzyon, karışıklık matrisleri, öğrenme eğrileri, ağırlıklar, tohumlar."""
import glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch
from ortak import *

SEK = os.path.join(SONUC, "sekil")
RENK = {"R": "#257de0", "G": "#f47230", "P": "#00b894"}
MAVI = LinearSegmentedColormap.from_list("mavi", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
import locale; locale.setlocale(locale.LC_NUMERIC, "tr_TR")
plt.rcParams.update({"axes.formatter.use_locale": True, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "text.color": "#191919", "axes.labelcolor": "#191919", "xtick.color": "#444444", "ytick.color": "#444444"})


def yaz(fig, ad):
    os.makedirs(SEK, exist_ok=True)
    fig.savefig(os.path.join(SEK, ad + ".png"), dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)


def oku(ad):
    yol = os.path.join(SONUC, "kosular", ad + ".json")
    return json.load(open(yol, encoding="utf-8")) if os.path.exists(yol) else None


def kutu(ax, x, y, w, h, t, fs=10):
    ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc="#eaf4f4", ec="#2a9d8f", lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)


def ok(ax, a, b):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color="#444444", lw=1.1, shrinkA=2, shrinkB=2))


# --- Veri hazırlama sırası
ad = ["Ham CSV ve\nşema kontrolü", "Eksik / sonsuz /\ntekrar temizliği", "IP çifti bazlı\n32'lik pencere", "Grup ve zaman\nbazlı ayrım", "Ölçekleme\n(eğitimden)", "RGB / GAF / RP\ngörüntüleri"]
fig, ax = plt.subplots(figsize=(9.6, 1.4)); ax.axis("off"); ax.set_xlim(-.05, 9.6); ax.set_ylim(-.1, 1.1)
for i, t in enumerate(ad):
    kutu(ax, i * 1.6, 0, 1.35, 1, t, 8.5)
    if i: ok(ax, (i * 1.6 - .25, .5), (i * 1.6 - .01, .5))
yaz(fig, "veri_akisi")

# --- Dönüşüm örnekleri: gerçek DDoS test penceresi (ornek_goruntuler ile aynı)
X, m = yukle()
eps = json.load(open(os.path.join(SONUC, "eps.json")))["secilen"]
i = int(m.index[m.pencere_id == 58436][0]); assert m.sinif[i] == "DDoS" and m.kume_ad[i] == "test"
x = torch.tensor(X[i:i + 1])
g = rgb(x)[0].numpy()
fig, ax = plt.subplots(1, 4, figsize=(9, 2.5))
for a, c, t in zip(ax, range(4), ("R: hacim (21 özellik)", "G: zaman (27 özellik)", "B: bağlantı (14 özellik)", "RGB")):
    if c < 3: a.imshow(g[c], cmap=LinearSegmentedColormap.from_list("k", ["#000000", ("#ff0000", "#00ff00", "#0000ff")[c]]), vmin=0, vmax=1, interpolation="nearest")
    else: a.imshow(g.transpose(1, 2, 0), interpolation="nearest")
    a.set_title(t, fontsize=10); a.set_xticks([0, 15, 31], ["1", "16", "32"]); a.set_yticks([0, 15, 31], ["1", "16", "32"]); a.set_xlabel("Sütun (özellik)")
    a.spines[:].set_visible(False)
ax[0].set_ylabel("Satır (akış sırası)")
fig.tight_layout(); yaz(fig, "rgb_ornek")

oz = "Bwd Packet Length Mean"; f = OZET["ozellikler"].index(oz); s = X[i, :, f].astype(float)
fi = np.arccos(np.clip(2 * s - 1, -1, 1)); G1 = np.cos(fi[:, None] + fi[None]); P1 = (np.abs(s[:, None] - s[None]) <= eps).astype(float)
for ad, M, kw, t, grup in (("gaf_ornek", G1, dict(cmap="RdBu_r", vmin=-1, vmax=1), "GAF, tek özellik", gaf(x)[0].numpy()),
                           ("rp_ornek", P1, dict(cmap="Greys", vmin=0, vmax=1), "RP, tek özellik", rp(x, eps)[0].numpy())):
    fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.7), gridspec_kw=dict(width_ratios=[1.35, 1.15, 1]))
    ax[0].plot(range(1, 33), s, color="#257de0", lw=2); ax[0].set_ylim(-.03, 1.03)
    ax[0].set_xlabel("Akış sırası"); ax[0].set_ylabel("Ölçeklenmiş değer"); ax[0].set_title(oz, fontsize=10)
    h = ax[1].imshow(M, interpolation="nearest", **kw); ax[1].set_title(t, fontsize=10)
    cb = fig.colorbar(h, ax=ax[1], fraction=.046, ticks=[-1, 0, 1] if ad[0] == "g" else [0, 1]); cb.outline.set_visible(False)
    ax[2].imshow(((grup + 1) / 2 if ad[0] == "g" else grup).transpose(1, 2, 0), interpolation="nearest"); ax[2].set_title("Modele verilen 3 kanal", fontsize=10)
    for a in ax[1:]: a.set_xticks([0, 15, 31], ["1", "16", "32"]); a.set_yticks([0, 15, 31], ["1", "16", "32"]); a.spines[:].set_visible(False)
    fig.tight_layout(); yaz(fig, ad)

# --- Adaptif füzyon şeması
fig, ax = plt.subplots(figsize=(9.6, 2.9)); ax.axis("off"); ax.set_xlim(-.05, 9.7); ax.set_ylim(-.1, 3.1)
for a, n in (("RGB", 2.25), ("GAF", 1.15), ("RP", .05)):
    kutu(ax, 0, n, 1.15, .75, f"{a}\n3×32×32", 9); kutu(ax, 1.5, n, 1.2, .75, "ResNet18\n32 boyut", 9)
    ok(ax, (1.17, n + .375), (1.48, n + .375)); ok(ax, (2.73, n + .375), (3.2, n + .375))
kutu(ax, 3.22, .05, .95, 2.95, "Üç özellik\nvektörü\n$v_1, v_2, v_3$", 9)
kutu(ax, 4.65, 2.05, 1.6, .75, "Birleştir + MLP\n96 → 32 → 3", 9); kutu(ax, 6.75, 2.05, 1.5, .75, "Softmax\n$a_1+a_2+a_3=1$", 9)
kutu(ax, 6.75, .3, 1.5, .75, "$\\sum a_k v_k$\n32 boyut", 9); kutu(ax, 8.6, .3, 1.0, .75, "Doğrusal\nkatman", 9)
ok(ax, (4.2, 2.42), (4.63, 2.42)); ok(ax, (6.28, 2.42), (6.73, 2.42)); ok(ax, (4.2, .67), (6.73, .67)); ok(ax, (7.5, 2.03), (7.5, 1.07)); ok(ax, (8.28, .67), (8.58, .67))
yaz(fig, "adaptif_sema")


def matris(ax, r, baslik):
    C = np.array(r["cm"]); O = C / C.sum(1, keepdims=True); ad = list(r["sinif"])
    ax.imshow(O, cmap=MAVI, vmin=0, vmax=1)
    for a in range(len(ad)):
        for b in range(len(ad)):
            ax.text(b, a, f"{C[a, b]}", ha="center", va="center", fontsize=8.5, color="white" if O[a, b] > .55 else "#191919")
    ax.set_xticks(range(len(ad)), ad, rotation=35 if len(ad) > 2 else 0, ha="right" if len(ad) > 2 else "center"); ax.set_yticks(range(len(ad)), ad)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title(baslik, fontsize=10); ax.spines[:].set_visible(False); ax.tick_params(length=0)


AD = "AdaptiveE"
if oku(f"coklu_{AD}_t42") and oku(f"ikili_{AD}_t42"):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw=dict(width_ratios=[1, 1.7]))
    matris(ax[0], oku(f"ikili_{AD}_t42"), "İkili sınıflandırma"); matris(ax[1], oku(f"coklu_{AD}_t42"), "Çok sınıflı sınıflandırma")
    fig.tight_layout(); yaz(fig, "karisiklik_adaptif")
ek = [("coklu_RGB_t42", "RGB"), ("coklu_GAF_t42", "GAF"), ("coklu_RP_t42", "RP"), ("coklu_Concat_t42", "Birleştirme"), ("coklu_Equal_t42", "Eşit ağırlık"), ("coklu_Adaptive_t42", "Adaptif (temel)"), ("coklu_LightGBM", "LightGBM"), ("coklu_CatBoost", "CatBoost")]
fig, ax = plt.subplots(2, 4, figsize=(19, 9.5))
for a, (n, t) in zip(ax.flat, ek): matris(a, oku(n), t)
fig.tight_layout(); yaz(fig, "karisiklik_digerleri")

# --- Öğrenme eğrileri (çok sınıflı, tohum 42)
L = [("RGB", "RGB"), ("GAF", "GAF"), ("RP", "RP"), ("Concat", "Birleştirme"), ("Equal", "Eşit ağırlık"), (AD, "Adaptif (dengeli)")]
fig, ax = plt.subplots(2, 3, figsize=(9.4, 4.4), sharex=True, sharey=True)
for a, (n, t) in zip(ax.flat, L):
    r = oku(f"coklu_{n}_t42")
    if not r: continue
    v = [q["dog_macro_f1"] for q in r["gecmis"]]; e = r["en_iyi_epoch"]
    a.plot(range(1, 31), v, color="#257de0", lw=2); a.plot(e, v[e - 1], "o", ms=7, color="#257de0", mec="white", mew=1.5)
    a.set_title(f"{t}: en iyi epoch {e}", fontsize=10); a.set_ylim(0, 1.02); a.grid(axis="y", color="#e6e6e6", lw=.8); a.set_axisbelow(True)
for a in ax[1]: a.set_xlabel("Epoch")
for a in ax[:, 0]: a.set_ylabel("Doğrulama Macro F1")
fig.tight_layout(); yaz(fig, "ogrenme_egrileri")

# --- Füzyon ağırlıkları
r = [oku(f"coklu_{AD}_t{z}") for z in (42, 43, 44)]
if all(r):
    fig, ax = plt.subplots(figsize=(8.4, 3.1)); sol = np.zeros(7)
    for t, n in zip("RGP", ("RGB", "GAF", "RP")):
        v = np.array([np.mean([q["agirlik"][c][t] for q in r]) for c in SINIFLAR])
        ax.barh(range(7), v, left=sol, height=.6, color=RENK[t], label=n, edgecolor="white", lw=1.5)
        for k in range(7):
            if v[k] > .07: ax.text(sol[k] + v[k] / 2, k, f"{v[k]:.2f}".replace(".", ","), ha="center", va="center", fontsize=8.5, color="white" if t == "R" else "#191919")
        sol += v
    ax.set_yticks(range(7), SINIFLAR); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Ortalama füzyon ağırlığı (test, 3 eğitimin ortalaması)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1), frameon=False); ax.tick_params(axis="y", length=0)
    yaz(fig, "agirliklar")

# --- Tohumlar arası dağılım
T = [("LightGBM", "LightGBM"), ("CatBoost", "CatBoost"), ("RGB", "RGB"), ("Concat", "Birleştirme"), ("Equal", "Eşit ağırlık"), ("Adaptive", "Adaptif (temel)"), (AD, "Adaptif (dengeli)")]
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.2), sharey=True)
for a, (gorev, b) in zip(ax, (("ikili", "İkili"), ("coklu", "Çok sınıflı"))):
    for k, (n, t) in enumerate(T):
        v = [r["macro_f1"] for z in (42, 43, 44) if (r := oku(f"{gorev}_{n}" + ("" if z == 42 and n in ("LightGBM", "CatBoost") else f"_t{z}")))]
        if not v: continue
        a.plot(v, [k] * len(v), "o", ms=8, color="#257de0", mec="white", mew=1.2, alpha=.85); a.plot([np.mean(v)] * 2, [k - .28, k + .28], color="#191919", lw=2)
    a.set_yticks(range(len(T)), [t for _, t in T]); a.set_title(b, fontsize=10); a.set_xlabel("Test Macro F1"); a.xaxis.set_major_locator(plt.MaxNLocator(5)); a.grid(axis="x", color="#e6e6e6", lw=.8); a.set_axisbelow(True)
ax[0].invert_yaxis(); fig.tight_layout(); yaz(fig, "tohumlar")
print(sorted(os.listdir(SEK)))
