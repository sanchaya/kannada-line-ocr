# Inscriptions and palm leaves

A mode for photos of stone inscriptions, rubbings (estampages) and palm-leaf manuscripts: restore the photo to black
letters on white, then read it with a model that has also learned the old letterforms.

- In the browser: [inscriptions.html](https://sanchaya.github.io/kannada-line-ocr/inscriptions.html). Pick stone,
  palm leaf or rubbing, then upload a photo. It shows the photo, the restored image and both readings (ours and Tesseract's).
- In a script: `python read_heritage.py photo.jpg --kind stone --save-restored`

## What is still missing: real photos with checked readings

No openly licensed set of Kannada inscription or palm-leaf photos with line-by-line readings could be found and
reached from here (see Sources below). So the model has only learned from drawn lines. On drawn lines it beats
Tesseract by far; on real Halmidi letters (a published hand copy with its reading) it is still wrong on four
letters in five, because real 5th-century letters look unlike any font it trains on. To measure and train on the
real thing:

- **Inscriptions:** 30 to 50 photos or rubbings, spread over the eras: Kadamba and Ganga (5th to 8th c.),
  Rashtrakuta and Chalukya (9th to 11th c.), Hoysala and Vijayanagara (12th to 16th c.). A few each of clean,
  weathered and broken stones.
- **Palm leaves:** 30 to 50 leaves, 16th to 19th c., both inked and uninked, with a few damaged ones.
- **The fastest source:** published hand copies with the reading printed line by line under them, as in
  Epigraphia Carnatica's plates. Each pair of lines is a checked training line. A few hundred lines across the eras
  would be enough to start.
- **For each:** the photo, and beside it a `.txt` with the same name holding its reading line by line, in modern
  Kannada Unicode as below, checked by someone who reads the script. Mark unreadable letters with `?`.
- Then: `python score_heritage.py --real FOLDER --kind stone --ckpt ckpt/heritage.pt --ckpt ckpt/last.pt --tesseract`
  (add `--lines` when each image is one cut-out line).

A few hundred checked lines would let the model learn from real wear, not only from the drawn kind.

## The restore step (`heritage.restore`, `docs/restore.js`)

1. **Grey:** a palm leaf's red channel, where the yellow leaf is bright and the ink dark; luminance for stone. A
   rubbing is turned negative first, since its letters are the light part.
2. **Take away the surface:** a heavy blur (1.5 letter heights) gives the slab's or leaf's own light and tone. What is
   darker than that is ink or the shadow in a groove; for stone, the lit wall of the groove counts too. Dividing by
   the surface evens out light falling across the stone.
3. **Threshold:** a light blur keeps strokes and drops grain finer than a stroke, then Otsu's threshold.
4. **Clean:** drop specks much smaller than a stroke, cracks (long, thin marks much larger than a letter) and solid
   blobs much larger than a letter (a leaf's string hole, a chip out of the stone).
   The reader and the browser (`restore(soft=True)`) keep each stroke's shading instead of the black-and-white cut:
   the threshold only says where the letters are, so cracks, holes and grain away from letters are cleared, while
   faint thin strokes next to a letter stay whole. Training still uses the black-and-white cut.
5. **Size:** every step is scaled to the letter size, measured from the photo: 0.45 of the spacing between lines
   (measured in upright strips across a wide leaf, so a slanting leaf still shows it), or a single line's height,
   or failing that the height of letter-like marks.
6. **Leaf on cloth:** a leaf photographed on a dark cloth is found first, and only the leaf is restored.

Reading: lines are found from the same line spacing, and a line much wider than 25 times its height (a palm leaf's
lines run the whole leaf) is read in pieces cut at the emptiest column, since the model squeezes anything wider.

The browser does the same in JavaScript; on the samples its result is within 1.5 grey levels of Python's on average
(3.3 on the real leaf).

## Training lines (`heritage.py`, `train_heritage.py`)

Half the lines are the usual print lines. The other half are classical Kannada text (Sanchaya's classical-kannada
collection) set in the old-script fonts (`fonts/dynasty`: Kadamba-Kakusthavarman, Gangga Marasimha,
Chalukya-Vijayaditya, Hoysala; and `fonts/karnata`), then made to look like:

- **stone:** a V-cut groove lit from one side, worn edges and lost strokes, grain, cracks, lichen and stains;
- **rubbing:** light letters on a dark, unevenly inked sheet;
- **palm leaf:** a yellow-brown leaf with fibres along it, soot in the incised strokes, stains, cracks, the string
  hole, lines drifting up and down.

Each line is then restored exactly as a real photo would be, and the model learns from the restored line.

**Labels:** modern Kannada Unicode, as epigraphists transcribe. ಱ and ೞ stay as their own letters. No Latin letters or
digits. 70% of lines have their spaces taken out, since most inscriptions and leaves run on without word gaps;
the score ignores spaces for the same reason.

`python train_heritage.py --corpus data/corpus/texts --ckpt ckpt/heritage.pt --minutes 60` goes on from a
checkpoint (copy `ckpt/last.pt` to `ckpt/heritage.pt` first). `--old-share` sets the share of old-script lines.

## Scores

Character error rate, spaces ignored. Inscription model = `ckpt/heritage.pt` (the print model trained on for 70 more
minutes on CPU, half old-script lines); page model = round 6 (release `model`, `last.pt`). Restored = the soft
restore above. Scored 2026-12-29.

| Test | Inscription model | Page model (round 6) | Tesseract |
|---|---|---|---|
| 90 drawn Halmidi lines (10 lines x stone, leaf, rubbing x 3 draws), restored | **26.1%** | 27.8% | 56.4% |
| the same, not restored | 53.2% | **47.7%** | 61.1% |
| drawn sample page (6 lines, Hoysala font): stone / leaf / rubbing, restored | **35.7 / 10.7 / 8.3%** | 49.3 / 30.3 / 24.3% | 76.3 / 68.7 / 66.7% |
| real letters: published Halmidi hand copy, 15 lines, restored | 82.5% | 83.4% | 91.5% |
| real stone: edge-enhanced photo of the Halmidi stone, restored | 100% | 100% | 94.8% |
| 16 MILE print pages (line CER) | 20.2% | **2.08%** | 4.75% |

By font on the drawn lines (an earlier run): about 14% for Karnata Bandipur, 24% for Hoysala and 80% for Kadamba. The inscription model is worse on print,
so the main page keeps the page model and only `inscriptions.html` uses this one. Round 6 is closer on drawn lines than
round 2 was, but the inscription model still reads every restored sample page better.

With the black-and-white restore (before 2026-12-29) the inscription model scored 30.9 / 33.2 / 24.2% on the drawn
stone / leaf / rubbing lines and 32.3 / 13.3 / 9.7% on the sample pages; the soft restore gives 26.2 / 28.2 / 24.0%
and 35.7 / 10.7 / 8.3%.

Real palm leaves (Anubhava Rasayana, a Servants Of Knowledge item on the Internet Archive): the restore gives clean
strokes with the string hole and the cloth gone, but the reading is still mostly wrong, as the leaf's
hand is unlike the fonts. There is no checked reading to score it against yet; 20 to 30 leaves with checked readings
would give a proper score. One leaf (leaf 30, item skn.anubhavarasayana0000unse2) is the real palm-leaf sample in docs/sample/leaf-real.jpg; the two real Halmidi images, shared by Om, are docs/sample/halmidi-copy.jpg and docs/sample/halmidi-stone.jpg.

## Sources looked at

| Source | What it has | Licence | Used |
|---|---|---|---|
| [vigneshbhatn/Ancient_Inscription_Reconstruction](https://github.com/vigneshbhatn/Ancient_Inscription_Reconstruction) | The Halmidi inscription's text, no images | MIT | Its first 10 lines are the held-out test text (`data/heritage/halmidi.txt`); its lines 11 and 12 are from another work and are left out |
| Mythic Society, Akshara Bhandara and Nakshe | Inscription photos and readings | Not stated; site not reachable from here | No |
| Mendeley "Ancient Kannada Handwritten Palm Leaf" | Palm-leaf images | CC BY-NC-ND 4.0 | No: no derivatives, not reachable from here |
| IIIT Hyderabad, Shilalekhya | 203 stone inscription photos from Wikimedia Commons with pixel masks, no readings | Public domain images | Not reachable from here; would test the restore step |
| Indiscapes2 | Palm-leaf page layouts | Research | No readings |
| sajjanvsl palm-leaf repositories on GitHub | A few real palm-leaf photos, no readings | None stated | Only looked at, to check the restore step; not in this repository |
| Servants Of Knowledge palm-leaf items on the Internet Archive | Palm-leaf scans | Per item | To come: archive.org can't be reached from where this was built |
