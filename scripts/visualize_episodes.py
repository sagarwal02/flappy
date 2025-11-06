#!/usr/bin/env python3
"""
Episode visualizer for GameNGen-Flappy.

Features
- Input: an episode .npz file or a directory of .npz files (frames[T,H,W,3], actions[T])
- Interactive playback with OpenCV (pause, step, change speed)
- Overlays: episode name, frame index, action (NOOP/FLAP)
- Optional export to MP4 or GIF with overlays
- Headless mode (--no-gui) to just batch-convert to GIF/MP4

Usage examples
--------------
# Watch episodes interactively at 15 FPS
python scripts/visualize_episodes.py --input data/episodes --fps 15

# Save all episodes to MP4 + GIF (no GUI)
python scripts/visualize_episodes.py --input data/episodes --no-gui --save-mp4 out_videos --save-gif out_gifs --fps 15

# Play a single episode, starting at index 3 (0-based)
python scripts/visualize_episodes.py --input data/episodes --start-episode 3
"""
import os, sys, argparse, glob, time
import numpy as np

# Optional deps
try:
    import cv2
except Exception as e:
    cv2 = None

try:
    import imageio
except Exception:
    imageio = None

def _list_episodes(path):
    if os.path.isdir(path):
        eps = sorted(glob.glob(os.path.join(path, "*.npz")))
    else:
        eps = [path]
    if not eps:
        raise FileNotFoundError(f"No .npz episodes found at {path}")
    return eps

def _load_episode(ep_path):
    data = np.load(ep_path)
    frames = data["frames"]  # (T,H,W,3) uint8
    actions = data["actions"]  # (T,) int
    return frames, actions

def _ensure_dir(path):
    if path is None: return None
    os.makedirs(path, exist_ok=True)
    return path

def _annotate(frame_rgb, t, action, ep_name, scale=1.0):
    # Draw a translucent bar and text; action color: NOOP gray, FLAP green
    import cv2
    H, W, _ = frame_rgb.shape
    bar_h = int(24 * scale)
    overlay = frame_rgb.copy()
    cv2.rectangle(overlay, (0,0), (W, bar_h), (0,0,0), -1)
    alpha = 0.5
    cv2.addWeighted(overlay, alpha, frame_rgb, 1-alpha, 0, frame_rgb)

    act_str = "FLAP" if int(action)==1 else "NOOP"
    act_color = (60, 200, 60) if int(action)==1 else (200, 200, 200)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = 0.5*scale
    th = max(1, int(1*scale))
    cv2.putText(frame_rgb, f"{ep_name}", (8, bar_h-6), font, fs, (255,255,255), th, cv2.LINE_AA)
    cv2.putText(frame_rgb, f"t={t}", (W-140, bar_h-6), font, fs, (255,255,255), th, cv2.LINE_AA)
    cv2.putText(frame_rgb, f"action={act_str}", (W-260, bar_h-6), font, fs, act_color, th, cv2.LINE_AA)
    return frame_rgb

def _write_video(out_path, frames_rgb, fps=15):
    if imageio is None:
        raise RuntimeError("imageio not installed. `pip install imageio imageio-ffmpeg`")
    with imageio.get_writer(out_path, fps=fps) as w:
        for fr in frames_rgb:
            w.append_data(fr)

def _write_gif(out_path, frames_rgb, fps=15):
    if imageio is None:
        raise RuntimeError("imageio not installed. `pip install imageio`")
    imageio.mimsave(out_path, frames_rgb, fps=fps)

def _play_episode(frames, actions, ep_name, fps=15, scale=1.0):
    if cv2 is None:
        raise RuntimeError("OpenCV not installed. `pip install opencv-python`")
    win = "GameNGen-Flappy viewer"
    delay_ms = max(1, int(1000/max(1e-6, fps)))
    paused = False
    t = 0
    while t < len(frames):
        fr = frames[t].copy()
        fr = _annotate(fr, t, actions[min(t, len(actions)-1)], ep_name, scale=scale)
        # Resize for display
        if scale != 1.0:
            fr = cv2.resize(fr, (int(fr.shape[1]*scale), int(fr.shape[0]*scale)))
        # Convert to BGR for OpenCV
        bgr = fr[:, :, ::-1]
        cv2.imshow(win, bgr)
        key = cv2.waitKey(0 if paused else delay_ms) & 0xFF
        if key in (ord('q'), 27):   # q or Esc
            break
        elif key == ord(' '):       # space to pause/resume
            paused = not paused
        elif key in (ord('d'), 83): # step forward (D / right arrow)
            t = min(t+1, len(frames)-1)
        elif key in (ord('a'), 81): # step back (A / left arrow)
            t = max(t-1, 0)
        elif key in (ord('='), ord('+')):
            fps = min(120, fps + 1)
            delay_ms = max(1, int(1000/max(1e-6, fps)))
        elif key in (ord('-'), ord('_')):
            fps = max(1, fps - 1)
            delay_ms = max(1, int(1000/max(1e-6, fps)))
        else:
            # default advance if not paused
            if not paused:
                t += 1
            else:
                # ignore keys while paused
                pass
    cv2.destroyAllWindows()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help=".npz file or directory containing episodes")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--scale", type=float, default=1.0, help="display scale factor")
    ap.add_argument("--start-episode", type=int, default=0, help="0-based index to start from when input is a dir")
    ap.add_argument("--max-episodes", type=int, default=None, help="limit number of episodes to process")
    ap.add_argument("--no-gui", action="store_true", help="do not open viewer; only save outputs if requested")
    ap.add_argument("--save-mp4", type=str, default=None, help="directory to save MP4s (with overlays)")
    ap.add_argument("--save-gif", type=str, default=None, help="directory to save GIFs (with overlays)")
    args = ap.parse_args()

    eps = _list_episodes(args.input)
    eps = eps[args.start_episode:]
    if args.max_episodes is not None:
        eps = eps[:args.max_episodes]

    _ensure_dir(args.save_mp4)
    _ensure_dir(args.save_gif)

    did_anything = False
    for ep_path in eps:
        ep_name = os.path.splitext(os.path.basename(ep_path))[0]
        frames, actions = _load_episode(ep_path)

        # Overlay text onto copies (we don't mutate originals)
        frames_ov = []
        for t in range(len(frames)):
            fr = frames[t].copy()
            fr = _annotate(fr, t, actions[min(t, len(actions)-1)], ep_name, scale=1.0)
            frames_ov.append(fr)

        if args.save_mp4:
            out_path = os.path.join(args.save_mp4, f"{ep_name}.mp4")
            _write_video(out_path, frames_ov, fps=args.fps)
            print(f"[saved] {out_path}")
            did_anything = True
        if args.save_gif:
            out_path = os.path.join(args.save_gif, f"{ep_name}.gif")
            _write_gif(out_path, frames_ov, fps=args.fps)
            print(f"[saved] {out_path}")
            did_anything = True

        if not args.no_gui:
            _play_episode(frames, actions, ep_name, fps=args.fps, scale=args.scale)
            did_anything = True

    if not did_anything:
        print("Nothing to do. Either enable GUI (default) or provide --save-mp4/--save-gif.")

if __name__ == "__main__":
    main()
