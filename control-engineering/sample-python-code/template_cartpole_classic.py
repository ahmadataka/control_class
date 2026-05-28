"""Starter template for Challenge 1: root-locus-based compensator.

This file is a working reference implementation. It already contains:
- the inverted-pendulum transfer function,
- a baseline compensator structure,
- a simulation loop for Gym's classic CartPole environment, and
- simple performance metrics.

Students should mainly tune the compensator zero/pole and scalar gain.
"""

import math
import time
from pathlib import Path

try:
    import numpy as np
    from control.matlab import TransferFunction, feedback, pzmap, rlocus, series
    from matplotlib import pyplot as plt
    from PIL import Image
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Please install: gym, numpy, control, matplotlib, scipy, pillow"
    ) from exc

try:
    import gym
except ImportError:
    import gymnasium as gym


LP = 0.5
MP = 0.1
MC = 1.0
G = 9.8
DT = 0.02
MAX_FORCE = 10.0
OUTPUT_DIR = Path(__file__).resolve().parent / "generated-plots"


def make_env(render_mode=None):
    env = gym.make("CartPole-v1", render_mode=render_mode)
    try:
        env.reset(seed=1)
    except TypeError:
        env.seed(1)
    return env


def reset_env(env):
    result = env.reset()
    if isinstance(result, tuple):
        return result[0]
    return result


def step_env(env, action):
    result = env.step(action)
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        done = terminated or truncated
        return obs, reward, done, info
    obs, reward, done, info = result
    return obs, reward, done, info


def pendulum_plant():
    """Return the linearized plant G(s)=theta(s)/F(s)."""
    a = G / (LP * (4.0 / 3.0 - MP / (MP + MC)))
    b = -1.0 / (LP * (4.0 / 3.0 - MP / (MP + MC)))
    c = b / (MP + MC)
    return TransferFunction([c], [1.0, 0.0, -a]), a


def make_compensator(a_value):
    """Baseline lead compensator.

    Students can tune `zero_location`, `pole_location`, and `gain`.
    """
    zero_location = 5.0 * math.sqrt(a_value)
    pole_location = 12.0 * math.sqrt(a_value)
    compensator = TransferFunction([1.0, zero_location], [1.0, pole_location])
    gain = 40.0
    return compensator, gain


def build_controller_state(compensated_system):
    num, den = compensated_system.num[0][0], compensated_system.den[0][0]
    # scipy is only needed here, so we keep the import local.
    from scipy.signal import tf2ss

    A_comp, B_comp, C_comp, D_comp = tf2ss(num, den)
    return (
        np.asarray(A_comp, dtype=float),
        np.asarray(B_comp, dtype=float),
        np.asarray(C_comp, dtype=float),
        np.asarray(D_comp, dtype=float),
    )


def evaluate_response(theta_values, time_values):
    theta_values = np.asarray(theta_values, dtype=float).reshape(-1)
    time_values = np.asarray(time_values, dtype=float).reshape(-1)
    if len(theta_values) < 3:
        return {
            "peak_angle_deg": 0.0,
            "peak_time": 0.0,
            "steady_state_error_deg": math.degrees(float(abs(theta_values[-1]))) if len(theta_values) else 0.0,
        }

    theta_abs = np.abs(theta_values)
    peak_idx = int(np.argmax(theta_abs))
    peak_value = float(theta_abs[peak_idx])
    steady_state_error = float(np.mean(theta_abs[-min(25, len(theta_abs)):]))

    return {
        "peak_angle_deg": math.degrees(peak_value),
        "peak_time": float(time_values[peak_idx]),
        "steady_state_error_deg": math.degrees(steady_state_error),
    }


def save_gif(frames, output_path, duration_ms=40):
    if not frames:
        return None
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pil_frames = [Image.fromarray(frame) for frame in frames]
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return output_path


def run_controller(render=False, sleep_time=0.0, max_steps=200, save_gif_output=True):
    render_mode = "rgb_array" if save_gif_output else None
    env = make_env(render_mode=render_mode)
    observation = reset_env(env)

    plant, a_value = pendulum_plant()
    compensator, gain = make_compensator(a_value)
    compensated_system = series(gain, compensator)

    print("Plant:", plant)
    print("Compensator:", compensator)
    print("Gain:", gain)
    print("Closed-loop poles:")
    poles, zeros = pzmap(feedback(series(compensator, plant) * gain), plot=False)
    print(poles)
    print(zeros)

    A_comp, B_comp, C_comp, D_comp = build_controller_state(compensated_system)
    controller_state = np.zeros((A_comp.shape[0], 1))

    theta_target = 0.0
    time_values = []
    state_values = []
    theta_values = []
    force_values = []
    frames = []
    total_reward = 0.0

    for step in range(max_steps):
        theta = float(observation[2])
        error = theta_target - theta
        error_vec = np.array([[error]], dtype=float)

        state_dot = A_comp @ controller_state + B_comp @ error_vec
        # Negative sign matches the CartPole left/right action convention.
        control_signal = -float((C_comp @ controller_state + D_comp @ error_vec)[0, 0])
        controller_state = controller_state + state_dot * DT

        action = 1 if control_signal > 0 else 0
        env.unwrapped.force_mag = abs(float(np.clip(control_signal, -MAX_FORCE, MAX_FORCE)))
        observation, reward, done, _ = step_env(env, action)

        total_reward += reward
        time_values.append(step * DT)
        state_values.append(np.asarray(observation, dtype=float))
        theta_values.append(theta)
        force_values.append(control_signal)
        if save_gif_output:
            frames.append(env.render())

        if render:
            if sleep_time > 0:
                time.sleep(sleep_time)

        if done:
            break

    env.close()
    metrics = evaluate_response(theta_values, time_values)
    gif_path = None
    if save_gif_output:
        gif_path = save_gif(frames, OUTPUT_DIR / "template_cartpole_classic.gif")
    return {
        "reward": total_reward,
        "time": np.asarray(time_values),
        "state": np.asarray(state_values),
        "theta": np.asarray(theta_values),
        "force": np.asarray(force_values),
        "metrics": metrics,
        "plant": plant,
        "compensator": compensator,
        "gain": gain,
        "gif_path": str(gif_path) if gif_path else None,
    }


def plot_root_locus(plant, compensator):
    plt.figure()
    rlocus(plant)
    plt.title("Original Plant Root Locus")
    plt.figure()
    rlocus(series(compensator, plant))
    plt.title("Compensated Root Locus")
    plt.show()


def plot_states(result):
    states = result["state"]
    if len(states) == 0:
        return

    time_values = result["time"]
    labels = [
        "Cart Position x",
        "Cart Velocity x_dot",
        "Pole Angle theta",
        "Pole Angular Velocity theta_dot",
    ]

    fig, axes = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
    for idx, label in enumerate(labels):
        axes[idx].plot(time_values, states[:, idx])
        axes[idx].set_ylabel(label)
        axes[idx].grid(True)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    result = run_controller(render=False, save_gif_output=True)
    print(f"Reward: {result['reward']:.0f}")
    print("Metrics:", result["metrics"])
    print("GIF:", result["gif_path"])
    plot_root_locus(result["plant"], result["compensator"])
    plot_states(result)
