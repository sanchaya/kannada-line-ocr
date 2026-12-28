"""Draw the test page's inscription samples: the first six Halmidi lines in the Hoysala font, carved, inked on a leaf
and rubbed. Writes docs/sample/{stone,leaf,rubbing}.jpg and docs/sample/halmidi.txt (their correct text)."""
import random
import numpy as np
import cv2
import synth, heritage

lines = [l.strip() for l in open('data/heritage/halmidi.txt', encoding='utf-8') if l.strip() and l[0] != '#'][:6]
rs = [synth.render(synth.norm(t), 'fonts/dynasty/Hoysala-Regular.ttf', 44) for t in lines]
w = max(r.shape[1] for r in rs)
page = np.vstack([np.pad(r, ((0, 0), (20, 20 + w - r.shape[1])), constant_values=255) for r in rs])
page = np.pad(page, 30, constant_values=255)
for kind, seed in [('stone', 11), ('leaf', 5), ('rubbing', 2)]:
    img = heritage.MAKE[kind](page, random.Random(seed), s=30)
    cv2.imwrite(f'docs/sample/{kind}.jpg', img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
open('docs/sample/halmidi.txt', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
