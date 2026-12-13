"""Offline dashboard publication. No network or synthetic generation."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['mart', 'refresh'])
    args = parser.parse_args()
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    from forecasting.mart import publish
    print(publish(Path(__file__).resolve().parents[1], args.mode))


if __name__ == '__main__':
    main()
