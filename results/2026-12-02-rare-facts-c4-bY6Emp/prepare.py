"""Prepare natural train/validation splits locally, reusing the pinned C4 reader."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments'))
import eco_data
if __name__ == '__main__':
    eco_data.SPLITS = {'train': (1024, 33554433), 'validation': (8, 262145)}
    eco_data.prepare(Path(__file__).parent / 'corpus', 174438191, 4, 30)
