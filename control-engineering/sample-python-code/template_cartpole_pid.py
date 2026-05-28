"""Starter template for Challenge 2: PID control.

This file is a working reference implementation for a PD/PID-style loop on
Gym's classic CartPole environment. The main quantities to tune are Kp, Kd, and Ki.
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
    a = G / (LP * (4.0 / 3.0 - MP / (MP + MC)))
    b = -1.0 / (LP * (4.0 / 3.0 - MP / (MP + MC)))
    c = b / (MP + MC)
    return TransferFunction([c], [1.0, 0.0, -a]), a


def initial_pid_guess(a_value):
    """Baseline PD values derived from the plant pole location.

    Students can replace these with their own Ziegler-Nichols estimate and
    then tune further.
    """
    td = 0.075
    kp = 80.0
    kd = 6.0
    ki = 0.0
    return kp, kd, ki, td


def pid_as_transfer_function(kp, kd, ki):
    return TransferFunction([kd, kp, ki], [1.0, 0.0])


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
    kp, kd, ki, _ = initial_pid_guess(a_value)
    pid_tf = pid_as_transfer_function(kp, kd, ki)
    closed_loop = feedback(series(pid_tf, plant))

    print("Plant:", plant)
    print(f"Kp={kp:.3f}, Kd={kd:.3f}, Ki={ki:.3f}")
    print("Closed-loop poles:")
    poles, zeros = pzmap(closed_loop, plot=False)
    print(poles)
    print(zeros)

    theta_target = 0.0
    previous_error = 0.0
    integral_error = 0.0

    time_values = []
    state_values = []
    theta_values = []
    force_values = []
    frames = []
    total_reward = 0.0

    for step in range(max_steps):
        theta = float(observation[2])
        error = theta_target - theta
        integral_error += error * DT
        derivative_error = (error - previous_error) / DT
        # Negative sign matches the CartPole left/right action convention.
        control_signal = -(kp * error + kd * derivative_error + ki * integral_error)
        previous_error = error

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
        gif_path = save_gif(frames, OUTPUT_DIR / "template_cartpole_pid.gif")
    return {
        "reward": total_reward,
        "time": np.asarray(time_values),
        "state": np.asarray(state_values),
        "theta": np.asarray(theta_values),
        "force": np.asarray(force_values),
        "metrics": metrics,
        "plant": plant,
        "pid_tf": pid_tf,
        "gif_path": str(gif_path) if gif_path else None,
    }


def plot_root_locus(plant, pid_tf):
    plt.figure()
    rlocus(plant)
    plt.title("Original Plant Root Locus")
    plt.figure()
    rlocus(series(pid_tf, plant))
    plt.title("Plant with PID/PD Controller")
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
    plot_root_locus(result["plant"], result["pid_tf"])
    plot_states(result)
