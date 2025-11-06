import os, math, argparse, torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from accelerate import Accelerator

from .dataset import FlappyEpisodeDataset
from .model import GameNGenFlappy

def train(args):
    accelerator = Accelerator()
    device = accelerator.device

    dataset = FlappyEpisodeDataset(
        data_dir=args.data_dir,
        image_size=args.image_size,
        context_frames=args.context_frames,
        action_horizon=args.action_horizon,
        cond_drop_prob=args.cond_drop_prob,
    )

    def collate(batch):
        # Make batch tensors; pad context if necessary
        B = len(batch)
        K = args.context_frames
        imgs = []
        ctxs = []
        acts = []
        use_ctx = []
        for b in batch:
            imgs.append(b["target_img"])
            acts.append(b["actions"])
            use_ctx.append(b["use_context"])
            if b["context_imgs"] is None:
                ctxs.append(torch.zeros(K, 3, args.image_size, args.image_size))
            else:
                c = b["context_imgs"]
                if c.shape[0] < K:
                    pad = torch.zeros(K - c.shape[0], 3, args.image_size, args.image_size)
                    c = torch.cat([pad, c], dim=0)
                elif c.shape[0] > K:
                    c = c[-K:]
                ctxs.append(c)
        batch_out = {
            "target_img": torch.stack(imgs, dim=0),
            "context_imgs": torch.stack(ctxs, dim=0),
            "actions": torch.stack(acts, dim=0),
            "use_context": torch.stack(use_ctx, dim=0),
        }
        return batch_out

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=4, collate_fn=collate, pin_memory=True)

    model = GameNGenFlappy(
        sd_model_dir=args.sd_model_dir,
        context_frames=args.context_frames,
        action_horizon=args.action_horizon,
        num_actions=2,
        noise_buckets=args.noise_buckets,
        use_v_pred=True,
    )

    # Collect trainable params (UNet + VAE decoder if you later choose to FT it)
    params = list(model.unet.parameters())  # FT UNet only by default
    optimizer = AdamW(params, lr=args.lr, weight_decay=0.0)
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    model.train()

    global_step = 0
    for epoch in range(args.epochs):
        pbar = tqdm(loader, disable=not accelerator.is_local_main_process)
        for batch in pbar:
            loss = model(batch, device, max_noise=args.max_noise)
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if accelerator.is_local_main_process:
                pbar.set_description(f"epoch {epoch} step {global_step} loss {loss.item():.4f}")

        if accelerator.is_local_main_process:
            # Save a lightweight checkpoint (UNet only) plus config
            out = os.path.join(args.out_dir, "checkpoints")
            os.makedirs(out, exist_ok=True)
            torch.save(model.unet.state_dict(), os.path.join(out, f"unet_ep{epoch}.pt"))
            cfg = {
                "sd_model_dir": args.sd_model_dir,
                "image_size": args.image_size,
                "context_frames": args.context_frames,
                "action_horizon": args.action_horizon,
                "noise_buckets": args.noise_buckets,
            }
            torch.save(cfg, os.path.join(args.out_dir, "config.pt"))

def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--sd-model-dir", type=str, default="runwayml/stable-diffusion-v1-5")
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--context-frames", type=int, default=4)
    ap.add_argument("--action-horizon", type=int, default=16)
    ap.add_argument("--max-noise", type=float, default=0.7)
    ap.add_argument("--noise-buckets", type=int, default=10)
    ap.add_argument("--cond-drop-prob", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--out-dir", type=str, default="outputs/flappy-sd15")
    return ap

if __name__ == "__main__":
    args = build_argparser().parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    train(args)
