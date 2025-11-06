# scripts/collect_flappy_episodes.py
import os, argparse, numpy as np, cv2

import gymnasium as gym
from gymnasium.wrappers import PixelObservationWrapper

# Make sure the env id is registered
try:
    import flappy_bird_gymnasium  # registers "FlappyBird-v0"
except Exception:
    pass


def collect(args):
    os.makedirs(args.out, exist_ok=True)

    # Build env
    if args.obs_type == "pixels":
        # Return image observations directly (HxWxC)
        #print("hi")
        env = gym.make("FlappyBird-v0", render_mode="rgb_array")
        #env = PixelObservationWrapper(env, pixels_only=True)
    else:
        # Vector state observations; still request rgb_array so we can record frames
        env = gym.make("FlappyBird-v0", render_mode="rgb_array")

    # Load PPO if provided
    ppo = None
    if args.policy == "ppo":
        try:
            from stable_baselines3 import PPO
            ppo = PPO.load(args.ppo_path)
            print(f"Loaded PPO from {args.ppo_path}")
        except Exception as e:
            print("WARNING: PPO model could not be loaded, falling back to random.", e)

    def get_frame_from_obs(env, obs):
        """Return an HxWx3 uint8 frame regardless of obs type."""
        if args.obs_type == "pixels":
            frame = obs  # PixelObservationWrapper returns an ndarray HxWxC
            if isinstance(frame, dict):  # Just in case a different wrapper returns a dict
                frame = frame.get("pixels")
        else:
            # When using state obs, fetch pixels from the renderer
            frame = env.render()
        if frame is None:
            # Safety fallback: sometimes first render() can be None, step once
            frame = np.zeros((args.resize, args.resize, 3), dtype=np.uint8)
        # Resize to square for the dataset
        frame = cv2.resize(frame, (args.resize, args.resize), interpolation=cv2.INTER_AREA)
        return frame.astype(np.uint8)

    for ep in range(args.episodes):
        frames, actions = [], []
        obs, info = env.reset()
        done = False
        t = 0

        # Capture a frame after reset
        frame = get_frame_from_obs(env, obs)
        frames.append(frame.astype(np.uint8))
        actions.append(0)  # pad with noop aligned to the first frame

        while not done and (args.max_steps is None or t < args.max_steps):
            # pick action
            if ppo is not None:
                action, _ = ppo.predict(obs, deterministic=False)
                action = int(action)
            else:
                action = env.action_space.sample()  # 0 noop, 1 flap

            # frame-skip
            total_reward = 0.0
            for _ in range(args.frame_skip):
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                # Record the rendered frame each step for smoother video
                frame = get_frame_from_obs(env, obs)
                frames.append(frame)
                actions.append(action)
                t += 1
                if terminated or truncated:
                    done = True
                    break

        ep_path = os.path.join(args.out, f"episode_{ep:04d}.npz")
        np.savez_compressed(
            ep_path,
            frames=np.stack(frames, axis=0),   # (T, H, W, 3) uint8
            actions=np.array(actions, dtype=np.int64),  # (T,)
        )
        print(f"Saved {ep_path} with {len(frames)} frames")

    env.close()


def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", type=str, default="data/episodes")
    ap.add_argument("--resize", type=int, default=128)
    ap.add_argument("--frame-skip", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--policy", type=str, choices=["random", "ppo"], default="ppo")
    ap.add_argument("--ppo-path", type=str, default="ckpts/ppo_flappy")
    ap.add_argument("--obs-type", choices=["pixels", "state"], default="pixels",
                    help="pixels = image observations; state = 1-D vector + use env.render() for frames")
    return ap


if __name__ == "__main__":
    args = build_argparser().parse_args()
    collect(args)

