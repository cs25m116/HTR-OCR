
import os, subprocess, sys
from pathlib import Path
d = Path(sys.argv[1])
results = d / 'results.json'
checkpoint, = d.glob('icl_*.pt')
args = [sys.executable, '-u', 'generic_trainer.py', '--mode', 'train', '--data-mode', 'real',
        '--dataset-root', 'data/iam_words_writer_split', '--epochs', '50', '--checkpoint', str(checkpoint),
        '--no-augmentation', '--device', 'cpu', '--context-lines', '1', '--valid-interval', '0',
        '--output-dir', str(d), '--results-json', str(results), '--seed', sys.argv[2]]
subprocess.run(args, check=True)
subprocess.run([sys.executable, '-B', str(d / 'evaluate_epoch50.py'), str(d)], check=True)
