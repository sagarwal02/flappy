#!/usr/bin/env python3
"""
generate_dataset_with_ppo.py
----------------------------
Use your Stable-Baselines3 PPO policy (typically MlpPolicy on state observations)
to generate training episodes for GameNGen-Flappy.

Each output .npz contains:
  - frames:  uint8 (T, H, W, 3) RGB frames (from env.render())
  - actions: int64 (T,)        action IDs (0=NOOP, 1=FLAP)
  - rewards: float32 (T,)      per-step rewards
  - dones:   uint8 (T,)        1 if episode terminated/truncated at that step else 0

Why this design?
- PPO trained on vector observations (MlpPolicy) expects a 1-D Box obs.
- We keep the env in state mode but enable render_mode='rgb_array' to record frames.
- This guarantees policy compatibility while giving you pixel data for diffusion training.

Usage
-----
# Deterministic policy rollout (stable reproducibility), 200 episodes
python scripts/generate_dataset_with_ppo.py \
  --ppo ckpts/ppo_flappy.zip \
  --out data/episodes_ppo \
  --episodes 200 --resize 128 --frame-skip 2 --deterministic

# If you trained with VecNormalize, pass its stats (.pkl)
python scripts/generate_dataset_with_ppo.py \
  --ppo ckpts/ppo_flappy.zip \
  --vecnorm ckpts/vecnormalize_stats.pkl \
  --out data/episodes_ppo_norm \
  --episodes 200

Requirements
------------
pip install gymnasium stable-baselines3 shimmy flappy-bird-gymnasium opencv-python numpy
"""
import os, argparse, time
import numpy as np
import gymnasium as gym
import cv2

def build_base_env(env_id: str, render_mode: str = "rgb_array"):
    # Gymnasium Flappy Bird; render_mode gives us RGB frames via env.render()
    try:
        import flappy_bird_gymnasium  # registers env id
    except Exception:
        pass
    env = gym.make(env_id, render_mode=render_mode)
    return env

def collect_with_policy(args):
    # Base environment for rendering + stepping in the non-normalized case
    base_env = build_base_env(args.env_id, render_mode="rgb_array")

    # Load PPO
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    model = PPO.load(args.ppo)
    use_vecnorm = False
    venv = None

    # If VecNormalize stats provided, set up a vectorized env and load stats
    if args.vecnorm is not None and os.path.isfile(args.vecnorm):
        def make_env():
            # Fresh base env for the vectorized wrapper; we also keep the original base_env for rendering
            return build_base_env(args.env_id, render_mode="rgb_array")
        venv = DummyVecEnv([make_env])
        venv = VecNormalize.load(args.vecnorm, venv)
        venv.training = False
        venv.norm_reward = False
        use_vecnorm = True

    os.makedirs(args.out, exist_ok=True)
    resize = (args.resize, args.resize)

    def get_frame_from_env():
        frame = base_env.render()
        if frame is None:
            # Safety fallback if some first renders return None
            frame = np.zeros((resize[1], resize[0], 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, resize, interpolation=cv2.INTER_AREA)
        # Ensure RGB uint8
        frame = frame.astype(np.uint8)
        return frame

    for ep in range(args.episodes):
        frames, actions, rewards, dones = [], [], [], []

        if use_vecnorm:
            obs = venv.reset()
            # DummyVecEnv returns obs with shape (1, N); model.predict handles that
            base_env.reset()  # keep renderer in sync
        else:
            obs, info = base_env.reset()

        # Capture an initial frame and a padded NOOP action so arrays align
        frame = get_frame_from_env()
        frames.append(frame)
        actions.append(0)     # noop padding for first frame
        rewards.append(0.0)
        dones.append(0)

        done = False
        t = 0
        while not done and (args.max_steps is None or t < args.max_steps):
            # Choose action via PPO
            if use_vecnorm:
                action, _ = model.predict(obs, deterministic=args.deterministic)
                # Step vectorized env
                next_obs, reward, terminated, truncated, infos = venv.step(action)
                obs = next_obs
                # Also step base_env to keep renderer in the same state
                # (VecEnv already stepped its own copy; we need to mirror the step on the base env)
                _obs2, _rew2, _term2, _trun2, _info2 = base_env.step(int(action[0]))
                done_flag = bool(terminated or truncated)
                r = float(reward[0])
            else:
                action, _ = model.predict(obs, deterministic=args.deterministic)
                next_obs, reward, terminated, truncated, info = base_env.step(int(action))
                obs = next_obs
                done_flag = bool(terminated or truncated)
                r = float(reward)

            # Frame-skip: we already executed 1 step above; do more if requested
            for _ in range(args.frame_skip - 1):
                if done_flag:
                    break
                if use_vecnorm:
                    # Step both envs
                    next_obs, reward, terminated, truncated, infos = venv.step(action)
                    _obs2, _rew2, _term2, _trun2, _info2 = base_env.step(int(action[0]))
                    obs = next_obs
                    done_flag = bool(terminated or truncated)
                    r += float(reward[0])
                else:
                    next_obs, reward, terminated, truncated, info = base_env.step(int(action))
                    obs = next_obs
                    done_flag = bool(terminated or truncated)
                    r += float(reward)

            # Record the rendered frame after the (skipped) steps
            frame = get_frame_from_env()
            frames.append(frame)
            actions.append(int(action if not use_vecnorm else action[0]))
            rewards.append(r)
            dones.append(1 if done_flag else 0)

            t += 1
            if done_flag:
                break

        out_path = os.path.join(args.out, f"episode_{ep:04d}.npz")
        np.savez_compressed(
            out_path,
            frames=np.stack(frames, axis=0),                 # (T, H, W, 3) uint8
            actions=np.asarray(actions, dtype=np.int64),     # (T,)
            rewards=np.asarray(rewards, dtype=np.float32),   # (T,)
            dones=np.asarray(dones, dtype=np.uint8),         # (T,)
        )
        print(f"[saved] {out_path}  T={len(frames)}")

    base_env.close()
    if venv is not None:
        venv.close()

def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo", type=str, required=True, help="Path to PPO .zip (SB3)")
    ap.add_argument("--vecnorm", type=str, default=None, help="Optional VecNormalize stats .pkl")
    ap.add_argument("--out", type=str, default="data/episodes_ppo")
    ap.add_argument("--env-id", type=str, default="FlappyBird-v0")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--resize", type=int, default=128)
    ap.add_argument("--frame-skip", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--deterministic", action="store_true", help="Use deterministic policy actions")
    return ap

if __name__ == "__main__":
    args = build_argparser().parse_args()
    collect_with_policy(args)
