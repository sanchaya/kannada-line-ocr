# Proofread corrections

Put corrections files here: the `…-corrections.json` files saved by the
[proofreading page](https://sanchaya.github.io/kannada-line-ocr/proofread.html)
(Save for training) or by the test page (Download corrections). On GitHub: Add file, Upload files.

Each file holds the image of every line that was checked, with its checked text.
When a file lands on `main`, the workflow `.github/workflows/corrections.yml` runs
`corrections.py` on every file in this folder and commits the lines to `real/`
(PNG files plus `real/lines.tsv`). `train.sh` mixes `real/` into training, a fifth of
each batch, so the next training run learns from them. A line already in `real/` is
replaced by the newer text, so a page can be proofread again and saved again.

To do the same by hand:

```
.venv/bin/python corrections.py corrections/*.json --out real
```

Never add lines from the MILE-IISc test pages (the test page's examples, or any page
listed in `pages.txt`): they score the model, so training on them would make the score
meaningless.
