"""Fine-tune the line model for stone inscriptions and palm leaves: half the lines are old-script lines drawn in the
dynasty and Karnata fonts, made to look carved or incised and then cleaned by heritage.restore, as at reading time;
the other half are the usual print lines, so it keeps reading print.

python train_heritage.py --corpus data/corpus/texts --ckpt ckpt/heritage.pt --minutes 60
Starts from --ckpt if it exists, otherwise copy the print model there first (cp ckpt/last.pt ckpt/heritage.pt).
Other options are train.py's. --old-fonts and --old-share set the old-script part.
"""
import argparse, sys
import synth, heritage, train

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument('--old-fonts', default='fonts/dynasty:3,fonts/karnata:1')
ap.add_argument('--old-share', type=float, default=0.5)
a, rest = ap.parse_known_args()
synth.sample = heritage.mixed(a.old_share, a.old_fonts.split(','))  # train.Lines draws through synth.sample
sys.argv = [sys.argv[0]] + rest
train.main()
