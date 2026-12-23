#!/bin/bash
# Kalan eğitimler + ek tohumlar. Bir eğitim ancak verilen saatten önce bitebilecekse başlar.
# Kullanım: bash src/05_gece.sh "2026-12-20 09:45"
SON=$(date -d "$1" +%s)
kos() { # tohum görev model tahmini_dakika
  [ -f "results/kosular/$2_$3_t$1.json" ] && return
  if [ $(( $(date +%s) + $4 * 60 )) -gt "$SON" ]; then echo "ATLANDI (süre): $1 $2 $3" >> results/egitim.log; return; fi
  .venv/Scripts/python.exe -W ignore src/03_egit.py --tohum $1 --gorev $2 --yalniz "$3" >> results/egitim.log 2>&1 || echo "HATA: $1 $2 $3" >> results/egitim.log
}
for g in coklu ikili; do kos 42 $g AdaptiveE 44; done
for a in RGB+GAF RGB+RP GAF+RP; do for g in coklu ikili; do kos 42 $g $a 30; done; done
for t in 43 44; do kos $t coklu RGB 15; done
for a in AdaptiveE Equal; do for t in 43 44; do kos $t coklu $a 44; done; done
for t in 43 44; do kos $t ikili RGB 15; done
for a in Concat Adaptive; do for t in 43 44; do kos $t coklu $a 44; done; done
for a in AdaptiveE Equal Concat Adaptive; do for t in 43 44; do kos $t ikili $a 44; done; done
echo "TAMAM $(date)" >> results/egitim.log
