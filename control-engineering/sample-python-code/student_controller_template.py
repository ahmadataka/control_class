"""Student template for controller design.

This file provides:
- the CartPole environment setup,
- the plant parameters,
- the simulation loop,
- state logging over time, and
- simple evaluation metrics.

Students should choose one design path:
- PID / PD / PI controller, or
- root-locus-based compensator.

The model, simulation loop, plotting, and logging are already provided.
Students still need to write the PID control-signal equation themselves.
For the compensator path, students only need to choose pole, zero, and gain.
"""

import math
import time

try:
    import numpy as np
    from matplotlib import pyplot as plt
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Please install: gym, numpy, matplotlib"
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
CONTROLLER_MODE = "pid"  # choose: "pid" or "compensator"


def make_env():
    env = gym.make("CartPole-v1")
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


def plant_parameters():
    a = G / (LP * (4.0 / 3.0 - MP / (MP + MC)))
    b = -1.0 / (LP * (4.0 / 3.0 - MP / (MP + MC)))
    c = b / (MP + MC)
    return {
        "lp": LP,
        "mp": MP,
        "mc": MC,
        "g": G,
        "a": a,
        "b": b,
        "c": c,
    }


def build_compensator_state(zero_location, pole_location, gain):
    """Convert a first-order compensator into a controller state equation."""
    from control.matlab import TransferFunction, series
    from scipy.signal import tf2ss

    compensator = TransferFunction([1.0, zero_location], [1.0, pole_location])
    compensator_with_gain = series(gain, compensator)
    num = compensator_with_gain.num[0][0]
    den = compensator_with_gain.den[0][0]
    Ac, Bc, Cc, Dc = tf2ss(num, den)
    return (
        float(Ac[0, 0]),
        float(Bc[0, 0]),
        float(Cc[0, 0]),
        float(Dc[0, 0]),
    )


def choose_compensator_parameters(params):
    """Students only edit these three values for the compensator design."""
    a_value = params["a"]

    # TODO:
    # Replace these placeholders with your own chosen values.
    zero_location = 0.0 * math.sqrt(a_value)
    pole_location = 1.0 * math.sqrt(a_value)
    gain = 0.0

    return zero_location, pole_location, gain


def initialize_memory(mode, params):
    """Store controller states here.

    Students may add more fields if needed.
    """
    memory = {"mode": mode}

    if mode == "pid":
        memory["integral_error"] = 0.0
        memory["previous_error"] = 0.0
    elif mode == "compensator":
        zero_location, pole_location, gain = choose_compensator_parameters(params)
        Ac, Bc, Cc, Dc = build_compensator_state(
            zero_location, pole_location, gain
        )
        memory["zero_location"] = zero_location
        memory["pole_location"] = pole_location
        memory["gain"] = gain
        memory["Ac"] = Ac
        memory["Bc"] = Bc
        memory["Cc"] = Cc
        memory["Dc"] = Dc
        memory["xc"] = 0.0
    else:
        raise ValueError(f"Unsupported CONTROLLER_MODE: {mode}")

    return memory


def pid_controller(observation, memory, params):
    """Students implement a PID/PD/PI-style controller here.

    Inputs:
    - observation = [x, x_dot, theta, theta_dot]
    - memory: dictionary for storing previous values between time steps
    - params: plant parameters from `plant_parameters()`

    Output:
    - control_signal: scalar force command in Newton
    """
    theta = float(observation[2])
    theta_target = 0.0
    error = theta_target - theta
    error_dot = (error - memory["previous_error"]) / DT
    memory["integral_error"] += error * DT

    # Students should tune these values themselves.
    kp = 0.0
    kd = 0.0
    ki = 0.0

    # TODO:
    # Write your own PID / PD / PI control equation below.
    # Example structure:
    # control_signal = -(kp * error + kd * error_dot + ki * memory["integral_error"])
    control_signal = 0.0

    memory["previous_error"] = error
    return control_signal


def compensator_controller(observation, memory, params):
    """Compensator path with pole/zero/gain chosen by students."""
    theta = float(observation[2])
    theta_target = 0.0
    error = theta_target - theta

    Ac = memory["Ac"]
    Bc = memory["Bc"]
    Cc = memory["Cc"]
    Dc = memory["Dc"]

    xc_dot = Ac * memory["xc"] + Bc * error
    memory["xc"] = memory["xc"] + xc_dot * DT

    # The sign convention is already handled for students here.
    control_signal = -(Cc * memory["xc"] + Dc * error)
    return control_signal


def student_controller(observation, memory, params):
    """Dispatch to the selected controller type."""
    mode = memory["mode"]

    if mode == "pid":
        return pid_controller(observation, memory, params)
    if mode == "compensator":
        return compensator_controller(observation, memory, params)
    raise ValueError(f"Unsupported controller mode: {mode}")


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


def run_controller(render=False, sleep_time=0.0, max_steps=200):
    env = make_env()
    observation = reset_env(env)
    params = plant_parameters()
    memory = initialize_memory(CONTROLLER_MODE, params)

    time_values = []
    state_values = []
    theta_values = []
    force_values = []
    total_reward = 0.0

    for step in range(max_steps):
        control_signal = float(student_controller(observation, memory, params))
        action = 1 if control_signal > 0 else 0
        env.unwrapped.force_mag = abs(float(np.clip(control_signal, -MAX_FORCE, MAX_FORCE)))
        observation, reward, done, _ = step_env(env, action)

        total_reward += reward
        time_values.append(step * DT)
        state_values.append(np.asarray(observation, dtype=float))
        theta_values.append(float(observation[2]))
        force_values.append(control_signal)

        if render:
            env.render()
            if sleep_time > 0:
                time.sleep(sleep_time)

        if done:
            break

    env.close()
    metrics = evaluate_response(theta_values, time_values)
    return {
        "reward": total_reward,
        "time": np.asarray(time_values),
        "state": np.asarray(state_values),
        "theta": np.asarray(theta_values),
        "force": np.asarray(force_values),
        "metrics": metrics,
        "params": params,
    }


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
    result = run_controller(render=False)
    print(f"Reward: {result['reward']:.0f}")
    print("Metrics:", result["metrics"])
    plot_states(result)
