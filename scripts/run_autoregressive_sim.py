import argparse
from gamengen_flappy.inference import build_argparser, rollout

if __name__ == "__main__":
    ap = build_argparser()
    args = ap.parse_args()
    rollout(args)
