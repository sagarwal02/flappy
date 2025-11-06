import os, argparse, torch, numpy as np, imageio
from tqdm import tqdm
from diffusers import DDIMScheduler
from einops import rearrange
from PIL import Image
import time

from .model import GameNGenFlappy, SD_SCALING

def to_tensor(img_uint8):
    x = torch.from_numpy(img_uint8).float() / 255.0  # (H,W,3), [0,1]
    x = x.permute(2,0,1)  # (3,H,W)
    return x

@torch.no_grad()
def rollout(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # load config
    cfg = torch.load(os.path.join(args.model_dir, "config.pt"))
    model = GameNGenFlappy(
        sd_model_dir=cfg["sd_model_dir"],
        context_frames=cfg["context_frames"],
        action_horizon=cfg["action_horizon"],
        num_actions=2,
        noise_buckets=cfg["noise_buckets"],
        use_v_pred=True,
    ).to(device)
    # Load UNet weights
    ckpt = os.path.join(args.model_dir, "checkpoints", sorted(os.listdir(os.path.join(args.model_dir, "checkpoints")))[-1])
    model.unet.load_state_dict(torch.load(ckpt, map_location=device))

    # DDIM scheduler for inference
    ddim = DDIMScheduler(prediction_type="v_prediction", beta_schedule="linear")
    ddim.set_timesteps(args.ddim_steps, device=device)

    # Seed episode for initial context (or take first few frames)
    ep = np.load(args.seed_episode)
    frames = ep["frames"]  # (T,H,W,3)
    actions = ep["actions"]  # (T,)

    # Build initial context K frames and L-1 actions (we will append new actions live)
    K = cfg["context_frames"]
    L = cfg["action_horizon"]
    assert len(frames) >= K+1, "Seed episode too short"
    ctx_imgs = frames[:K]  # (K, ...)
    # Start with last L actions from seed slice (pad left)
    a_seq = actions[:K]  # just to have some start; will be updated
    a_seq = a_seq.tolist()
    a_seq = ([0]*(L-len(a_seq))) + a_seq  # left pad

    # Prepare context latents
    ctx_tensors = torch.stack([to_tensor(im) for im in ctx_imgs]).unsqueeze(0).to(device)  # (1,K,3,H,W)
    ctx_tensors = (ctx_tensors*2.0)-1.0
    with torch.no_grad():
        ctx_latents = []
        for k in range(K):
            z = model.encode_img(ctx_tensors[:,k])
            ctx_latents.append(z)
        ctx_latents = torch.stack(ctx_latents, dim=1).view(1, -1, *z.shape[-2:])  # (1,4K,h,w)

    # Start from the K-th frame as last known frame
    last_frame = frames[K-1]
    generated = []
    dt = 1.0/max(1, args.fps)

    for step in tqdm(range(args.num_steps)):
        # get next action from policy: here we use a simple scripted policy that flaps near pipes
        # or random; you can replace with keyboard polling or a trained policy.
        if args.random_actions:
            next_a = np.random.choice([0,1], p=[0.85,0.15])  # mostly no-op
        else:
            # heuristic: flap every N frames
            next_a = 1 if (step % 8 == 0) else 0
        a_seq = (a_seq + [next_a])[-L:]

        # Action tokens
        actions_tensor = torch.tensor(a_seq, dtype=torch.long, device=device).unsqueeze(0)  # (1,L)
        noise_bucket = torch.zeros(1, dtype=torch.long, device=device)  # no extra context noise at inference

        # DDIM sampling init
        B = 1
        _, _, h, w = ctx_latents.shape
        lat = torch.randn(B, 4, h, w, device=device)  # start from noise

        # Concatenate context
        unet_in = torch.cat([lat, ctx_latents], dim=1)

        # DDIM iterative denoising (few steps)
        for i, t in enumerate(ddim.timesteps):
            # Predict v and compute prev noises
            enc_states = model.cond(actions_tensor, noise_bucket)
            model_pred = model.unet(unet_in, t, encoder_hidden_states=enc_states).sample
            lat = ddim.step(model_output=model_pred, timestep=t, sample=lat).prev_sample
            unet_in = torch.cat([lat, ctx_latents], dim=1)

        # Decode latent to image
        img = model.decode_latents(lat)
        img = (img.clamp(-1,1)+1.0)/2.0
        img_np = (img[0].permute(1,2,0).cpu().numpy()*255).astype("uint8")
        generated.append(img_np)

        # Update context by appending the newly generated frame
        # Encode new frame latent
        new_ctx_img = torch.from_numpy(img_np).float().permute(2,0,1)/255.0
        new_ctx_img = ((new_ctx_img*2.0)-1.0).unsqueeze(0).to(device)
        with torch.no_grad():
            new_lat = model.encode_img(new_ctx_img)  # (1,4,h,w)
        # roll context
        ctx_latents = torch.cat([ctx_latents[:,4:,:], new_lat], dim=1)  # drop first 4 channels (=1 frame), append new

        if args.fps > 0:
            time.sleep(dt)

    # Save GIF if requested
    if args.gif:
        imageio.mimsave(args.gif, generated, fps=args.fps if args.fps>0 else 10)
        print(f"Saved GIF to {args.gif}")

def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--seed-episode", type=str, required=True)
    ap.add_argument("--num-steps", type=int, default=600)
    ap.add_argument("--ddim-steps", type=int, default=4)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--random-actions", action="store_true", default=False)
    ap.add_argument("--gif", type=str, default="out_sim.gif")
    return ap

if __name__ == "__main__":
    args = build_argparser().parse_args()
    rollout(args)
