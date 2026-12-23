"""Temizleme -> IP çifti bazlı pencereleme -> sızıntısız bölme -> yalnızca eğitimde öğrenilen ölçekleme.

Pencere: aynı gün, aynı IP çifti, zaman sıralı, örtüşmeyen 32 akış.
Etiket : pencerede saldırı akışı varsa o saldırı; birden fazla saldırı türü varsa pencere atılır.
Bölme  : - saldırı içermeyen IP çiftleri: çift bütün olarak tek kümeye gider (tüm günler birlikte)
         - Botnet (5 ayrı çift)         : çift bazlı
         - 172.16.0.1|192.168.10.50    : neredeyse tüm saldırılar bu tek çiftte; çift bölünemediği için
           her (gün, alt saldırı) kronolojik olarak tam dakika sınırlarından kesilir (hedef %70/%15/%15);
           kesim dakikasını aşan pencereler atılır. Aynı dakika iki kümede bulunamaz.
"""
import json, os, sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = 32
SALDIRGAN = "172.16.0.1|192.168.10.50"
ORAN = np.array([0.70, 0.15, 0.15])
KUME = np.array(["egitim", "dogrulama", "test"])

HACIM = ["Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets", "Total Length of Bwd Packets",
         "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
         "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
         "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std",
         "Packet Length Variance", "Average Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size",
         "act_data_pkt_fwd"]
ZAMAN = ["Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s",
         "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
         "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
         "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
         "Active Mean", "Active Std", "Active Max", "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min"]
BAGLANTI = ["Protocol", "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
            "URG Flag Count", "CWE Flag Count", "Fwd Header Length", "Bwd Header Length", "Down/Up Ratio",
            "Init_Win_bytes_forward", "Init_Win_bytes_backward", "min_seg_size_forward"]
SINIF = {"BENIGN": "Normal", "DDoS": "DDoS", "PortScan": "PortScan", "Bot": "Botnet",
         "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS Slowhttptest": "DoS", "DoS slowloris": "DoS",
         "FTP-Patator": "Brute Force", "SSH-Patator": "Brute Force", "Web Attack - Brute Force": "Web Attack",
         "Web Attack - XSS": "Web Attack", "Web Attack - Sql Injection": "Web Attack",
         "Infiltration": "Diğer", "Heartbleed": "Diğer"}
SINIFLAR = ["Normal", "DDoS", "DoS", "PortScan", "Botnet", "Brute Force", "Web Attack"]


def acgozlu(boyut):
    """Grupları büyükten küçüğe, hedefine oranla en çok açığı olan kümeye yerleştirir."""
    hedef, dolu, sonuc = ORAN * boyut.sum(), np.zeros(3), {}
    for g, n in boyut.sort_values(ascending=False, kind="stable").items():
        k = int(np.argmax(hedef - dolu))
        sonuc[g] = k
        dolu[k] += n
    return sonuc


def kes(bas, son):
    """İki kesim dakikası seçer: hedef oranlara en yakın, üç küme de dolu. Kümeyi ve kesimleri döndürür."""
    dk = np.unique(bas)
    en, sec = None, None
    hedef = ORAN * len(bas)
    for i, t1 in enumerate(dk):
        for t2 in dk[i + 1:]:
            say = np.array([(son < t1).sum(), ((bas >= t1) & (son < t2)).sum(), (bas >= t2).sum()])
            if say.min() == 0:
                continue
            h = np.abs(say - hedef).sum()
            if en is None or h < en:
                en, sec = h, (t1, t2)
    return sec


def yerlestir(bas, son, t1, t2):
    return np.select([son < t1, (bas >= t1) & (son < t2), bas >= t2], [0, 1, 2], -1)


def main():
    ozet = {}
    d = pd.read_parquet(os.path.join(KOK, "data", "ham.parquet"))
    d["Label"] = d["Label"].str.replace(r"\s*-\s*(?=Brute Force|XSS|Sql)", " - ", regex=True)
    ozet["ham"] = len(d)
    ozet["ham_sinif"] = d.Label.value_counts().to_dict()
    oz = HACIM + ZAMAN + BAGLANTI
    gecersiz = ~np.isfinite(d[oz].to_numpy(np.float64)).all(1)
    ozet["eksik_sonsuz"] = int(gecersiz.sum())
    d = d[~gecersiz]
    tekrar = d.drop(columns=["dosya", "satir"]).duplicated()
    ozet["tekrar"] = int(tekrar.sum())
    d = d[~tekrar]
    ozet["temiz"] = len(d)

    a, b = d["Source IP"], d["Destination IP"]
    d["cift"] = np.where(a < b, a + "|" + b, b + "|" + a)
    d["gun"] = d.zaman.dt.day
    d = d.sort_values(["gun", "cift", "zaman", "dosya", "satir"], kind="stable").reset_index(drop=True)
    g = d.groupby(["gun", "cift"], sort=False)
    sira, boy = g.cumcount().to_numpy(), g["satir"].transform("size").to_numpy()
    d = d[sira < boy // W * W].reset_index(drop=True)
    ozet["pencerede_akis"] = len(d)
    n = len(d) // W
    X = d[oz].to_numpy(np.float64).reshape(n, W, len(oz))
    et = d.Label.to_numpy().reshape(n, W)
    m = d.iloc[::W][["gun", "cift"]].reset_index(drop=True)
    m["bas"] = d.zaman.to_numpy()[::W]
    m["son"] = d.zaman.to_numpy()[W - 1::W]
    sal = et != "BENIGN"
    m["saldiri_akis"] = sal.sum(1)
    tur = [np.unique(r[s]) for r, s in zip(et, sal)]
    m["alt"] = [("BENIGN" if len(t) == 0 else t[0] if len(t) == 1 else "COKLU") for t in tur]
    ozet["pencere_toplam"], ozet["pencere_coklu"] = n, int((m.alt == "COKLU").sum())
    m["sinif"] = m.alt.map(SINIF)
    ozet["pencere_diger"] = int((m.sinif == "Diğer").sum())
    tut = m.sinif.isin(SINIFLAR).to_numpy()
    X, m = X[tut], m[tut].reset_index(drop=True)
    m["kume"] = -1

    # 1) Botnet çiftleri ve saldırısız çiftler: grup bazlı
    bot = set(m.loc[m.sinif == "Botnet", "cift"])
    bk = acgozlu(m[m.sinif == "Botnet"].groupby("cift").size())
    s = m.cift.isin(bot)
    m.loc[s, "kume"] = m.loc[s, "cift"].map(bk)
    s = ~m.cift.isin(bot) & (m.cift != SALDIRGAN)
    m.loc[s, "kume"] = m.loc[s, "cift"].map(acgozlu(m[s].groupby("cift").size()))

    # 2) Saldırgan çift: kronolojik bloklar
    at = []
    for gun, gg in m[m.cift == SALDIRGAN].groupby("gun"):
        ss = gg[gg.sinif != "Normal"]
        if len(ss) == 0:  # saldırısız gün (varsa) bütün olarak eğitime
            m.loc[gg.index, "kume"] = 0
            continue
        kesim = {}
        for alt, h in ss.groupby("alt"):
            hb, hs = h.bas.dt.floor("min").to_numpy(), h.son.dt.floor("min").to_numpy()
            kesim[alt] = kes(hb, hs)
            if kesim[alt] is None:  # tek pencereli alt tür (Sql Injection): eğitimde kalır
                kesim[alt] = (np.datetime64("2100-01-01"),) * 2
            m.loc[h.index, "kume"] = yerlestir(hb, hs, *kesim[alt])
        # normal pencereler: zamanca en yakın saldırının kesim dakikalarına göre
        nn = gg[gg.sinif == "Normal"]
        if len(nn):
            ta, tn = ss.bas.to_numpy().astype("int64"), nn.bas.to_numpy().astype("int64")
            yakin = ss.alt.to_numpy()[np.abs(tn[:, None] - ta[None]).argmin(1)]
            nb, ns = nn.bas.dt.floor("min").to_numpy(), nn.son.dt.floor("min").to_numpy()
            m.loc[nn.index, "kume"] = [int(yerlestir(x, y, *kesim[z])) for x, y, z in zip(nb, ns, yakin)]
        at += list(gg.index[m.loc[gg.index, "kume"] == -1])
        # güvenlik: hâlâ daha ileri bir kümeyle aynı dakikayı paylaşan pencereyi at
        gg = m.loc[gg.index]
        gg = gg[gg.kume >= 0]
        for k in (0, 1):
            ileri = gg[gg.kume > k]
            dk = set(ileri.bas.dt.floor("min")) | set(ileri.son.dt.floor("min"))
            q = gg[(gg.kume == k) & (gg.bas.dt.floor("min").isin(dk) | gg.son.dt.floor("min").isin(dk))]
            at += list(q.index)
    ozet["sinirda_atilan"] = len(at)
    ozet["sinirda_atilan_sinif"] = m.loc[at, "sinif"].value_counts().to_dict()
    tut = ~m.index.isin(at)
    X, m = X[tut], m[tut].reset_index(drop=True)
    assert (m.kume >= 0).all()

    # Ölçekleme: işaretli log + eğitim kümesinin %0,5-%99,5 aralığı -> [0,1]
    X = np.sign(X) * np.log1p(np.abs(X))
    e = X[m.kume.to_numpy() == 0].reshape(-1, len(oz))
    # Seyrek özelliklerde yüzdelik aralık sıfıra çökebilir; o zaman eğitim min-maks kullanılır
    lo, hi = np.percentile(e, 0.5, axis=0), np.percentile(e, 99.5, axis=0)
    dar = hi - lo < 1e-9
    lo, hi = np.where(dar, e.min(0), lo), np.where(dar, e.max(0), hi)
    sabit = hi - lo < 1e-9
    ozet["egitimde_sabit"] = [oz[i] for i in np.flatnonzero(sabit)]
    X = np.clip((X[..., ~sabit] - lo[~sabit]) / (hi - lo)[~sabit], 0, 1).astype(np.float32)
    kalan = [f for f, z in zip(oz, sabit) if not z]
    grup = [0 if f in HACIM else 1 if f in ZAMAN else 2 for f in kalan]

    m.insert(0, "pencere_id", np.arange(len(m)))
    m["y"] = m.sinif.map({c: i for i, c in enumerate(SINIFLAR)})
    m["kume_ad"] = KUME[m.kume]
    np.save(os.path.join(KOK, "data", "X.npy"), X)
    m.to_parquet(os.path.join(KOK, "data", "pencereler.parquet"))
    m.drop(columns=["y", "kume"]).to_csv(os.path.join(KOK, "results", "pencere_listesi.csv"), index=False, encoding="utf-8-sig")
    tablo = pd.crosstab(m.sinif, m.kume_ad)[list(KUME)].reindex(SINIFLAR)
    tablo["toplam"] = tablo.sum(axis=1)
    tablo.to_csv(os.path.join(KOK, "results", "kume_dagilimi.csv"), encoding="utf-8-sig")
    ozet.update(ozellikler=kalan, grup=grup, siniflar=SINIFLAR, pencere_son=len(m), kume=m.kume_ad.value_counts().to_dict())
    json.dump(ozet, open(os.path.join(KOK, "results", "veri_ozeti.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # Denetimler
    gr = m[m.cift != SALDIRGAN].groupby("cift").kume.nunique()
    assert gr.max() == 1, "bir IP çifti birden fazla kümede"
    s = m[m.cift == SALDIRGAN]
    kk = s.assign(dk=s.bas.dt.floor("min")).groupby("dk").kume.nunique()
    assert kk.max() == 1, "aynı dakika birden fazla kümede"
    assert np.isfinite(X).all()
    u, ilk, ters = np.unique(X.reshape(len(X), -1).round(4).view(f"V{X[0].nbytes}").ravel(), return_index=True, return_inverse=True)
    eg = np.zeros(len(u), bool); eg[ters[m.kume.to_numpy() == 0]] = True
    print("eğitimde birebir aynısı olan test penceresi:", int(eg[ters[m.kume.to_numpy() == 2]].sum()))
    print(json.dumps({k: v for k, v in ozet.items() if k not in ("ham_sinif", "ozellikler", "grup")}, ensure_ascii=False, indent=1))
    print(tablo); print(pd.crosstab(m.alt, m.kume_ad)[list(KUME)]); print(X.shape, np.bincount(grup))


if __name__ == "__main__":
    main()
