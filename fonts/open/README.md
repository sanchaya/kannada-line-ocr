# Open-licence Kannada fonts

Taken from Sanchaya's font collection (fonts.sanchaya.net, github.com/sanchaya/fonts) for drawing training lines.
Each font keeps its own licence; licence texts that came with the fonts are in `licenses/`.

| File | Font | Licence |
|---|---|---|
| AnekKannada-Regular.ttf | Anek Kannada, The Anek Project Authors | SIL OFL 1.1 |
| Badami-Regular.ttf | Badami, NLCI | SIL OFL 1.1 |
| HindMysuru-Regular.otf | Hind Mysuru, Indian Type Foundry | SIL OFL 1.1 |
| Hubballi-Regular.ttf | Hubballi, The Hubballi Project Authors | SIL OFL 1.1 |
| Kedage-n.ttf, Kedage-b.ttf | Kedage, Indian Institute of Science | GNU GPL |
| Kolar-Regular.otf | Kolar, Indian Type Foundry | SIL OFL 1.1 |
| Malige-n.ttf | Malige, Indian Institute of Science | GNU GPL |
| SakalBharati.ttf | Sakal Bharati, C-DAC GIST Pune | SIL OFL 1.1 |
| TiroKannada-Regular.ttf | Tiro Kannada, The Indigo Project Authors | SIL OFL 1.1 |
| Benne-Regular.ttf | Benne, The Benne Project Authors | SIL OFL 1.1 |
| Kaveri-Regular.ttf, Kaveri-Bold.ttf | Kaveri, NLCI | SIL OFL 1.1 |
| Nanni-Regular.ttf | Nanni, Sunil Jayaprakash | SIL OFL 1.1 |
| Sampige.ttf | Sampige, Indian Institute of Science | SIL OFL 1.1 (the file said "All rights reserved"; its licence fields now carry the OFL, as Sanchaya's font list records) |
| Devama.ttf | Devama, K P Rao | SIL OFL 1.1 (its Kannada letters sit at Devanagari code points, so lines are drawn through that mapping) |

Benne, Kaveri, Nanni and Devama draw some conjuncts wrongly or not at all; `synth.py` leaves those lines out for them.
Nudi, Praja and Kuvempu Praja are not kept here: `fetch_fonts.sh` takes them from github.com/sanchaya/fonts at training time.
