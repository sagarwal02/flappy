import os, argparse, flappy_bird_gymnasium
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

def train(args):
    # Use RGB environment + simple CNN policy
    def make_env():
        return gym.make("FlappyBird-v0", render_mode=None)
    env = make_vec_env(make_env, n_envs=args.n_envs)

    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=args.logdir, learning_rate=1e-4, n_steps=2048)
    model.learn(total_timesteps=args.total_steps)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    model.save(args.save_path)
    print("Saved PPO to", args.save_path)

def build_argparser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-steps", type=int, default=500000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--save-path", type=str, default="ckpts/ppo_flappy.zip")
    ap.add_argument("--logdir", type=str, default="logs/ppo")
    return ap

if __name__ == "__main__":
    args = build_argparser().parse_args()
    train(args)
