"""Fine-tune the line model on handwritten Kannada words, mixed with the usual drawn print lines so it keeps reading print.

python train_handwriting.py --corpus data/corpus/texts --ckpt ckpt/handwriting.pt --real data/handwriting/train --real-share 0.6 --minutes 60
Starts from --ckpt if it exists, otherwise copy the print model there first (cp ckpt/last.pt ckpt/handwriting.pt).
Other options are train.py's; --real-share is the handwritten share of each batch.
"""
import corrections, handwriting, train

corrections.load = handwriting.load  # train.Lines reads --real folders through corrections.load
train.main()
