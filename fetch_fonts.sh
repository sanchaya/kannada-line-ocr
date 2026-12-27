#!/usr/bin/env bash
# Fonts drawn at training time but not kept in this repo: Nudi (Unicode versions) and Praja / Kuvempu Praja
# (pre-Unicode), from Sanchaya's font collection (github.com/sanchaya/fonts, the source of fonts.sanchaya.net).
# Pre-Unicode fonts need their own byte encoding, so corpus lines are converted with the tables of Sanchaya's
# font converter (github.com/sanchaya/kannada-font-converter) into fonts/extra/*/pairs.tsv.
# Needs node and git. Run after setup.sh.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
if [ ! -d data/sanchaya-fonts/static ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/sanchaya/fonts data/sanchaya-fonts
  git -C data/sanchaya-fonts sparse-checkout set static/Fonts/Nudi_Fonts static/Fonts/Praja "static/Fonts/Kuvempu Praja"
fi
[ -d data/converter ] || git clone -q --depth 1 https://github.com/sanchaya/kannada-font-converter data/converter
F=data/sanchaya-fonts/static/Fonts
rm -rf fonts/extra && mkdir -p fonts/extra/nudi fonts/extra/praja fonts/extra/kuvempu-praja
cp "$F"/Nudi_Fonts/NUDI\ UNI*.ttf fonts/extra/nudi/
cp "$F"/Praja/*.TTF fonts/extra/praja/
cp "$F"/Kuvempu\ Praja/*.ttf fonts/extra/kuvempu-praja/
# 60,000 corpus lines for the pre-Unicode fonts; only lines that convert back to the same Unicode are kept
.venv/bin/python -c "
import glob, random, synth
c = synth.Corpus(sorted(glob.glob('data/corpus/texts/*.txt')), set(synth.charset()))
r = random.Random(11)
print('\n'.join(c.sample(r) for _ in range(60000)))" > data/legacy-lines.txt
node legacy_u2a.js data/converter/js/app.js prakashak < data/legacy-lines.txt > fonts/extra/praja/pairs.tsv
node legacy_u2a.js data/converter/js/app.js nudi < data/legacy-lines.txt > fonts/extra/kuvempu-praja/pairs.tsv
echo "Extra fonts: $(ls fonts/extra/nudi | wc -l) Nudi, $(ls fonts/extra/praja/*.TTF | wc -l) Praja, $(ls fonts/extra/kuvempu-praja/*.ttf | wc -l) Kuvempu Praja"
