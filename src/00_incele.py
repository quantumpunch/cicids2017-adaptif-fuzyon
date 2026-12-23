"""Ham CICIDS2017 (GeneratedLabelledFlows) dosyalarını okur, inceler ve tek parquet'e toplar."""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAM = os.path.join(KOK, "data", "raw")

# Dosyaların gerçek zaman sırası
SIRA = [
    "Monday-WorkingHours", "Tuesday-WorkingHours", "Wednesday-workingHours",
    "Thursday-WorkingHours-Morning-WebAttacks", "Thursday-WorkingHours-Afternoon-Infilteration",
    "Friday-WorkingHours-Morning", "Friday-WorkingHours-Afternoon-PortScan",
    "Friday-WorkingHours-Afternoon-DDos",
]


def oku(ad):
    yol = glob.glob(os.path.join(HAM, "**", ad + ".pcap_ISCX.csv"), recursive=True)
    assert len(yol) == 1, (ad, yol)
    df = pd.read_csv(yol[0], encoding="cp1252", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    return df


def main():
    parcalar = []
    for no, ad in enumerate(SIRA):
        df = oku(ad)
        n = len(df)
        bos = df["Label"].isna()
        df = df[~bos].copy()
        df["dosya"] = no
        df["satir"] = np.arange(len(df))
        # 12 saatlik yazım: mesai 08:00-17:59 olduğundan 1-7 arası saatler öğleden sonradır
        t = pd.to_datetime(df["Timestamp"].str.strip(), dayfirst=True, format="mixed")
        t = t.where(t.dt.hour >= 8, t + pd.Timedelta(hours=12))
        df["zaman"] = t
        geri = (t.diff().dt.total_seconds() < 0).mean()
        sayisal = df.select_dtypes("number")
        print(f"\n== {ad}: satır {n}, boş {int(bos.sum())}, kalan {len(df)}")
        print("   zaman", t.min(), "->", t.max(), f"| geriye giden satır oranı {geri:.3f}",
              f"| saniyeli: {(t.dt.second != 0).any()}")
        print("   NaN satır", int(sayisal.isna().any(axis=1).sum()),
              "| inf satır", int(np.isinf(sayisal).any(axis=1).sum()),
              "| tam tekrar", int(df.drop(columns=["dosya", "satir"]).duplicated().sum()))
        for etiket, g in df.groupby("Label"):
            print(f"   {etiket!r}: {len(g)} | {g.zaman.min():%H:%M}-{g.zaman.max():%H:%M}"
                  f" | kaynak IP {g['Source IP'].nunique()} | hedef IP {g['Destination IP'].nunique()}")
        parcalar.append(df)
    d = pd.concat(parcalar, ignore_index=True)
    d["Label"] = d["Label"].str.replace(r"[^\x20-\x7e]+", "-", regex=True).str.strip()
    print("\nTOPLAM", d.shape)
    print(d["Label"].value_counts().to_string())
    print(d.dtypes[d.dtypes == "object"])
    d.to_parquet(os.path.join(KOK, "data", "ham.parquet"))


if __name__ == "__main__":
    main()
