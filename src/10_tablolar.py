"""Sonuç tabloları: karşılaştırma, tekrarlar, Welch t testi, katkı, ağırlık, süre ve hata analizi.
results/kosular ve results/tahmin dosyalarından hesaplanır; ham veri gerekmez. Çıktı: results/tablolar/*.csv"""
from scipy.stats import ttest_ind
from ortak import *

CIK = os.path.join(SONUC, "tablolar"); os.makedirs(CIK, exist_ok=True)
TOHUM, GOREV, ONERILEN = (42, 43, 44), ("ikili", "coklu"), "AdaptiveE"
AD = {"LightGBM": "LightGBM", "CatBoost": "CatBoost", "RGB": "RGB + ResNet18", "GAF": "GAF + ResNet18", "RP": "RP + ResNet18",
      "Concat": "Concatenation Fusion", "Equal": "Equal Weight Fusion", "Adaptive": "Adaptive Fusion (temel)", "AdaptiveE": "Adaptive Fusion (dengeli)"}
M = pd.read_csv(os.path.join(SONUC, "pencere_listesi.csv"))


def oku(g, a, t=42):
    ek = "" if t == 42 and a in ("LightGBM", "CatBoost") else f"_t{t}"
    yol = os.path.join(SONUC, "kosular", f"{g}_{a}{ek}.json")
    return json.load(open(yol, encoding="utf-8")) if os.path.exists(yol) else None


def tum(g, a, k="macro_f1"): return [r[k] for t in TOHUM if (r := oku(g, a, t))]


def yaz(ad, satir):
    d = pd.DataFrame(satir); d.to_csv(os.path.join(CIK, ad + ".csv"), index=False, encoding="utf-8-sig", float_format="%.4f")
    print(f"\n== {ad}\n{d.to_string(index=False, float_format=lambda v: f'{v:.4f}')}")


# Bütün yöntemler, tohum 42 (3.2, 3.3, 3.4)
yaz("karsilastirma", [dict(gorev=g, yontem=AD[a], **{k: oku(g, a)[k] for k in ("accuracy", "precision", "recall", "macro_f1", "fpr")}) for g in GOREV for a in AD])
# Tekrarlar: ortalama ve standart sapma (3.4)
yaz("tekrarlar", [dict(gorev=g, yontem=AD[a], egitim=len(v), ortalama=np.mean(v), std=np.std(v, ddof=1), en_dusuk=min(v), en_yuksek=max(v))
                  for g in GOREV for a in AD if len(v := tum(g, a)) > 1])
# Önerilen yöntemin farkı rastlantıdan ayırt ediliyor mu?
yaz("welch_t_testi", [dict(gorev=g, onerilen=AD[ONERILEN], karsilastirilan=AD[a], fark=np.mean(tum(g, ONERILEN)) - np.mean(tum(g, a)),
                           p=ttest_ind(tum(g, ONERILEN), tum(g, a), equal_var=False).pvalue) for g in GOREV for a in ("RGB", "Concat", "Equal")])
# Sınıf bazında F1, tekrarların ortalaması
yaz("sinif_f1", [dict(sinif=c, pencere=oku("coklu", "RGB")["sinif"][c]["n"], **{AD[a]: np.mean([r[c]["f1"] for r in tum("coklu", a, "sinif")]) for a in AD}) for c in SINIFLAR])
# Temsil çıkarma deneyleri (3.5)
yaz("katki_analizi", [dict(temsiller=a.replace(ONERILEN, "RGB+GAF+RP"), **{g: oku(g, a)["macro_f1"] for g in GOREV}) for a in ("RGB", "GAF", "RP", "RGB+GAF", "RGB+RP", "GAF+RP", ONERILEN)])
# Füzyon ağırlıkları, üç tohumun ortalaması (3.6)
yaz("agirliklar", [dict(model=AD[a], gorev=g, sinif=c, **{n: np.mean([w[c][k] for w in tum(g, a, "agirlik")]) for k, n in (("R", "RGB"), ("G", "GAF"), ("P", "RP"))})
                   for a in ("Adaptive", ONERILEN) for g in GOREV for c in SINIFLAR])
# Süreler (3.7)
D = json.load(open(os.path.join(SONUC, "donusum.json"), encoding="utf-8"))["ms"]
yaz("sureler", [dict(yontem=AD[a], donusum_ms=None if a in ("LightGBM", "CatBoost") else D.get(a, D["RGP"]), egitim_sn=oku("coklu", a)["egitim_sn"], tahmin_sn=oku("coklu", a)["tahmin_sn"]) for a in AD])


# Hata analizi: tahminler test pencereleriyle aynı sıradadır
def tahmin(ad):
    z = np.load(os.path.join(SONUC, "tahmin", ad + "_t42.npz")); return z["y"], z["p"]


y, p = tahmin("coklu_" + ONERILEN)
T = M[M["kume_ad"] == "test"].reset_index(drop=True); assert (T["sinif"].map(SINIFLAR.index).to_numpy() == y).all()
h = T.assign(tahmin=[SINIFLAR[i] for i in p])[y != p]
yaz("hatalar", h.groupby(["sinif", "alt", "tahmin"]).size().reset_index(name="pencere").sort_values("pencere", ascending=False))
yaz("yanlis_alarm_ciftleri", h[h.sinif == "Normal"].groupby("cift").size().reset_index(name="yanlis_alarm").sort_values("yanlis_alarm", ascending=False).head(10))
y, r = tahmin("coklu_RGB"); q = {a: tahmin("coklu_" + a)[1] for a in ("GAF", "RP")}
yaz("tamamlayicilik", [dict(temsil=a, RGB_hatasi=int((r != y).sum()), bu_temsil_dogru=int(((r != y) & (v == y)).sum()), RGB_dogruyken_hata=int(((r == y) & (v != y)).sum())) for a, v in q.items()])
