# Çoklu Görüntü Dönüşümü ve Adaptif Özellik Füzyonu ile Ağ Saldırılarının Tespiti

BMT426 Görüntü İşleme dersi dönem projesi (şablon 1b), CICIDS2017 GeneratedLabelledFlows.

Kurulum: Python 3.12, `pip install -r requirements.txt` (PyTorch için CUDA 12.6 sürümü: `--extra-index-url https://download.pytorch.org/whl/cu126`).
Veri: GeneratedLabelledFlows CSV dosyaları ([resmî sayfa](https://www.unb.ca/cic/datasets/ids-2017.html), [kullanılan kopya](https://huggingface.co/datasets/bencorn/CICIDS2017)) `data/raw/` altına açılır; veri seti depoya eklenmez.

| Sıra | Betik | İş |
|---|---|---|
| 1 | `src/00_incele.py` | Ham CSV dosyalarını okur, denetler, birleştirir |
| 2 | `src/01_hazirla.py` | Temizleme, 32 akışlık pencereler, sızıntısız bölme, ölçekleme |
| 3 | `src/02_klasik.py --tohum 42` | LightGBM ve CatBoost |
| 4 | `src/03_egit.py --eps-sec`, `--ent-sec`, `--tohum 42` | RP eşiği, entropi katsayısı, ResNet18 eğitimleri |
| 5 | `src/08_sure.py` | Görüntü dönüşüm süreleri |
| 6 | `src/04_ornek_goruntu.py`, `src/06_sekiller.py` | Şekiller |
| 7 | `src/10_tablolar.py` | Karşılaştırma tabloları, tekrarlar, Welch t testi, katkı ve hata analizi (`results/tablolar/`; ham veri gerekmez) |

Not: `--ent-sec` en yüksek doğrulama puanlı katsayıyı (0,10) yazar; raporda 0,01 kullanılmıştır. Gerekçesi `results/ent.json` ve rapor 1.7'dedir.
`src/05_gece.sh` ve `src/09_gece2.sh` eğitimleri sıraya koyar (ikincisi eksik tekrarları tamamlar); sonucu olan eğitim atlanır.

Depoya eklenmeyenler: ham veri (`data/`) ve eğitilmiş ağırlıklar (`results/*.pt`, dosya başına 128 MB).

## Hangi kod nerede?

| Konu | Dosya |
|---|---|
| Ön işleme, trafik pencereleri, veri bölme | `src/01_hazirla.py` |
| RGB, GAF, RP dönüşümleri ve ölçütler | `src/ortak.py` |
| ResNet18 kolları; birleştirme, eşit ağırlıklı ve adaptif füzyon; ikili ve 7 sınıflı eğitim | `src/03_egit.py` |
| LightGBM ve CatBoost | `src/02_klasik.py` |
| Karışıklık matrisleri, öğrenme eğrileri, füzyon ağırlıkları | `src/06_sekiller.py` |
