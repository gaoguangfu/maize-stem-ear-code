"""Predict a binary stem mask from a cropped RGB image."""

from argparse import ArgumentParser
from pathlib import Path

from phenomics import segment


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input crop")
    parser.add_argument("--weights", type=Path, required=True, help="Trained stem checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG mask")
    args = parser.parse_args()
    segment("stem", args.input, args.weights, args.output)


if __name__ == "__main__":
    main()
