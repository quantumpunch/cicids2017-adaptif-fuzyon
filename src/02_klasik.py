"""LightGBM ve CatBoost: aynı pencerelerden özellik başına ortalama, std, min, maks (62x4)."""
import argparse, time
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
from ortak import *

ap = argparse.ArgumentParser()
ap.add_argument("--tohum", type=int, default=42)
T = ap.parse_args().tohum
X, m = yukle()
k = m.kume.to_numpy()
t = time.time()
Z = np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1)], 1)
tz = time.time() - t
for gorev in ("ikili", "coklu"):
    y, adlar = etiket(m, gorev)
    e, d, s = k == 0, k == 1, k == 2
    for ad in ("LightGBM", "CatBoost"):
        t = time.time()
        if ad == "LightGBM":
            c = LGBMClassifier(n_estimators=1000, learning_rate=0.05, random_state=T, n_jobs=8, verbose=-1)
            c.fit(Z[e], y[e], eval_set=[(Z[d], y[d])], callbacks=[early_stopping(50, verbose=False)])
        else:
            c = CatBoostClassifier(iterations=1000, learning_rate=0.1, random_seed=T, thread_count=8, verbose=0,
                                   loss_function="Logloss" if gorev == "ikili" else "MultiClass", allow_writing_files=False)
            c.fit(Z[e], y[e], eval_set=(Z[d], y[d]), early_stopping_rounds=50)
        te = time.time() - t
        t = time.time()
        p = np.asarray(c.predict(Z[s])).ravel().astype(int)
        tt = time.time() - t
        r = metrikler(y[s], p, adlar)
        r["dogrulama_macro_f1"] = metrikler(y[d], np.asarray(c.predict(Z[d])).ravel().astype(int), adlar)["macro_f1"]
        r.update(model=ad, gorev=gorev, egitim_sn=te, tahmin_sn=tt, donusum_sn=tz, pencere=int(s.sum()))
        r["tohum"] = T
        kaydet(f"{gorev}_{ad}" + ("" if T == 42 else f"_t{T}"), r)
        print(gorev, ad, {a: round(r[a], 4) for a in ("dogrulama_macro_f1", "accuracy", "macro_f1", "fpr", "egitim_sn")},
              {a: round(v["f1"], 3) for a, v in r["sinif"].items()})
