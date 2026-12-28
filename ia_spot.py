"""Tag each page of a full-read batch with its script and language (langid.py), beside the batch's text.

.venv/bin/python ia_spot.py out/full     # after ia_full.py run; needs data/langid.json (langid.py build)
Writes spot.csv (a row per book, as spot_books.py) and spot-pages.jsonl (each page's tag) into the batch folder.
Tags other than Kannada (Sanskrit, Tulu, Konkani) are leads to check, not facts.
"""
import csv, glob, json, os, subprocess, sys
import langid, spot_books


def main(folder):
    here = os.path.dirname(os.path.abspath(__file__))
    model = langid.Model.load(os.path.join(here, 'data', 'langid.json'))
    rev = subprocess.run(['git', '-C', here, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    rows = []
    with open(os.path.join(folder, 'spot-pages.jsonl'), 'w', encoding='utf-8') as pj:
        for f in sorted(glob.glob(os.path.join(folder, '*.json'))):
            if os.path.basename(f) == 'batch.json':
                continue
            d = json.load(open(f, encoding='utf-8'))
            pages = [p for p in d['pages'] if 'lines' in p]  # pages that failed to open have no lines
            row, tags = spot_books.book_row(model, d['identifier'], pages)
            rows.append({**row, 'spotter': rev})
            pj.write(json.dumps({'identifier': d['identifier'], 'pages': tags}, ensure_ascii=False) + '\n')
    if rows:
        with open(os.path.join(folder, 'spot.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), 'books tagged')
    return rows


if __name__ == '__main__':
    rows = main(sys.argv[1])
    assert all(r['pages'] >= 0 for r in rows)
