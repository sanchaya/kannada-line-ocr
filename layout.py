"""Kept for older scripts: the column finder and the line spacing check now live in read_page.py, and read_page
uses them by default."""
import read_page
from read_page import LAST, blocks, find_lines, letters_only, letter_height, pitch, despeckle  # noqa: F401


def use():
    """Nothing to do now: read_page finds columns and lines this way already."""
