import os, argparse
from gamengen_flappy.train import build_argparser as build_train_ap, train

if __name__ == "__main__":
    ap = build_train_ap()
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    train(args)
