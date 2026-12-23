#!/bin/bash
# İkinci gece: eksik tekrarlar. Önce ikili füzyonlar, sonra 7 sınıf.
# Kullanım: bash src/09_gece2.sh "2026-12-21 09:10"
SON=$(date -d "$1" +%s)
kos() { # tohum görev model tahmini_dakika
  [ -f "results/kosular/$2_$3_t$1.json" ] && return
  if [ $(( $(date +%s) + $4 * 60 )) -gt "$SON" ]; then echo "ATLANDI (süre): $1 $2 $3" >> results/egitim.log; return; fi
  echo "BASLA $(date +%H:%M) $1 $2 $3" >> results/egitim.log
  .venv/Scripts/python.exe -W ignore src/03_egit.py --tohum $1 --gorev $2 --yalniz "$3" >> results/egitim.log 2>&1 || echo "HATA: $1 $2 $3" >> results/egitim.log
}
for a in AdaptiveE Equal Concat; do for t in 43 44; do kos $t ikili $a 44; done; done
kos 44 coklu Concat 44
for t in 43 44; do kos $t ikili Adaptive 44; done
for t in 43 44; do kos $t coklu Adaptive 44; done
echo "TAMAM2 $(date)" >> results/egitim.log
