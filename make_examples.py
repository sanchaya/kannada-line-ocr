"""Write the test page's example pages: real scans from MILE-IISc's Apache-2.0 sets (test pages only, never trained on),
each with its checked text, plus small thumbnails for the examples list.

python make_examples.py   (needs fetch_scans.sh to have run)
"""
import os
from PIL import Image
import synth
from evaluate import gt_lines

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'docs', 'sample')
PAGES = [('tulu', 'TuluDocuments', 'B05_P20'), ('sanskrit', 'SanskritPagesUsingKannadaScript', 'B03_P27'),
         ('konkani', 'KonkaniDocumentsInKannadaScript', 'B03_p27')]


def thumb(src, dst):
    im = Image.open(src).convert('L'); im.thumbnail((112, 150)); im.save(dst, quality=80)


if __name__ == '__main__':
    os.makedirs(os.path.join(OUT, 'thumbs'), exist_ok=True)
    for name, d, p in PAGES:
        d = os.path.join('data', 'scans', d)
        assert p in open(os.path.join(d, 'test.txt')).read().split(), f'{p} is a training page'
        im = Image.open(os.path.join(d, 'images', p + '.tif')).convert('L')
        im.thumbnail((2000, 2000))
        im.save(os.path.join(OUT, name + '.jpg'), quality=82)
        open(os.path.join(OUT, name + '.txt'), 'w', encoding='utf-8').write(
            '\n'.join(synth.norm(t) for t, _ in gt_lines(os.path.join(d, 'groundtruth', p + '.xml'))) + '\n')
        thumb(os.path.join(OUT, name + '.jpg'), os.path.join(OUT, 'thumbs', name + '.jpg'))
    for name in ('page', 'leaf-real'):
        thumb(os.path.join(OUT, name + '.jpg'), os.path.join(OUT, 'thumbs', name + '.jpg'))
    print('wrote', OUT)
