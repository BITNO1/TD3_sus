from pathlib import Path
import csv
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from suspension_td3.agents import ConstrainedTD3, TD3
from suspension_td3.config import EnvConfig, TrainConfig
from suspension_td3.controllers import LQRController, SkyhookPID, residual_lqr_force
from suspension_td3.env import QuarterCarPSCEnv
from suspension_td3.metrics import summarize_rollout
from suspension_td3.replay_buffer import ReplayBuffer


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_training_road() -> str:
    return str(np.random.choice(["A", "B", "C", "Composite"], p=[0.15, 0.20, 0.35, 0.30]))


def rollout_controller(controller_name, road_profile, env_config, lqr=None, agent=None):
    env = QuarterCarPSCEnv(env_config)
    obs, _ = env.reset(options={"road_type": "C"})
    env.road_profile = road_profile.copy()
    obs = env._build_obs(0.0)
    pid = SkyhookPID()

    history = {
        "acc": [],
        "force": [],
        "deflection": [],
        "tire_deflection": [],
        "elec_power": [],
        "drive_power": [],
        "regen_power": [],
        "force_rate": [],
        "constraint_cost": [],
        "comfort_violation": [],
    }
    done = False
    last_force = 0.0

    while not done:
        if controller_name == "Passive":
            force = 0.0
        elif controller_name == "PID":
            force = float(np.clip(pid.compute(env.state[1]), -env.cfg.max_force, env.cfg.max_force))
        elif controller_name == "LQR":
            force = float(np.clip(lqr.compute(env.state), -env.cfg.max_force, env.cfg.max_force))
        elif controller_name == "Constrained RRL":
            delta_force = float(agent.select_action(obs)[0])
            force = residual_lqr_force(env, lqr, delta_force)
        elif controller_name == "Comfort TD3":
            force = float(np.clip(agent.select_action(obs)[0], -env.cfg.max_force, env.cfg.max_force))
        else:
            raise ValueError(f"Unknown controller: {controller_name}")

        obs, _, terminated, truncated, info = env.step([force])
        history["acc"].append(info["zs_dd"])
        history["force"].append(info["force"])
        history["deflection"].append(info["deflection"])
        history["tire_deflection"].append(info["tire_deflection"])
        history["elec_power"].append(info["elec_power"])
        history["drive_power"].append(info["drive_power"])
        history["regen_power"].append(info["regen_power"])
        history["force_rate"].append((force - last_force) / env.cfg.dt)
        history["constraint_cost"].append(info["constraint_cost"])
        history["comfort_violation"].append(info["comfort_violation"])
        last_force = force
        done = terminated or truncated

    return history, summarize_rollout(history, env.cfg.dt)


def train_constrained_td3(
    env_config: EnvConfig,
    train_config: TrainConfig,
    output_dir: Path,
    include_comfort_baseline: bool = True,
    comfort_baseline_episodes: int | None = None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(train_config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = QuarterCarPSCEnv(env_config)
    lqr = LQRController(env)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    agent = ConstrainedTD3(
        state_dim,
        action_dim,
        train_config.residual_max_force,
        train_config,
        device,
    )
    buffer = ReplayBuffer(state_dim, action_dim, train_config.replay_size, device)

    total_timesteps = 0
    train_updates = 0
    episode_rewards = []
    latest_train_metrics = {}
    training_start_time = time.time()

    print(f"Using compute device: {device}")
    print("=== 1. Training constrained residual TD3 controller ===")
    for episode in range(train_config.episodes):
        road_type = sample_training_road()
        obs, _ = env.reset(seed=train_config.seed + episode, options={"road_type": road_type})
        done = False
        episode_reward = 0.0
        episode_cost = 0.0
        episode_energy = 0.0
        episode_start = time.time()

        while not done:
            total_timesteps += 1
            if total_timesteps < train_config.start_timesteps:
                delta_force = np.random.uniform(
                    -train_config.residual_max_force,
                    train_config.residual_max_force,
                )
            else:
                exploration_std = max(
                    train_config.exploration_floor,
                    train_config.exploration_scale
                    * train_config.residual_max_force
                    * (0.997**episode),
                )
                noise = np.random.normal(0.0, exploration_std)
                delta_force = float(
                    np.clip(
                        agent.select_action(obs)[0] + noise,
                        -train_config.residual_max_force,
                        train_config.residual_max_force,
                    )
                )

            total_force = residual_lqr_force(env, lqr, delta_force)
            next_obs, reward, terminated, truncated, info = env.step([total_force])
            done = terminated or truncated
            residual_cost = (delta_force / max(train_config.residual_max_force, 1e-6)) ** 2
            replay_cost = info["constraint_cost"] + train_config.residual_cost_weight * residual_cost
            buffer.add(obs, [delta_force], next_obs, reward, replay_cost, done)
            obs = next_obs

            episode_reward += reward
            episode_cost += replay_cost * env.cfg.dt
            episode_energy += info["drive_power"] * env.cfg.dt

            if (
                buffer.size >= train_config.min_replay_size
                and total_timesteps >= train_config.start_timesteps
                and total_timesteps % train_config.train_every_steps == 0
            ):
                latest_train_metrics = agent.train(buffer, train_config.batch_size)
                train_updates += 1

            if total_timesteps % train_config.progress_every_steps == 0:
                elapsed = time.time() - training_start_time
                phase = "warmup" if total_timesteps < train_config.start_timesteps else "train"
                print(
                    f"[Progress] episode={episode + 1:03d}/{train_config.episodes} | "
                    f"step={total_timesteps:7d} | phase={phase:<6} | "
                    f"buffer={buffer.size:7d} | updates={train_updates:6d} | "
                    f"lambda={agent.lagrange:6.2f} | elapsed={elapsed:7.1f}s"
                )

        episode_rewards.append(episode_reward)
        if (episode + 1) % train_config.print_every_episodes == 0 or episode == 0:
            avg20 = float(np.mean(episode_rewards[-20:]))
            print(
                f"Episode {episode + 1:03d}/{train_config.episodes} | "
                f"Road={road_type:<9} | Reward={episode_reward:9.2f} | "
                f"Avg20={avg20:9.2f} | CostInt={episode_cost:7.4f} | "
                f"Energy={episode_energy:8.2f} J | Lambda={agent.lagrange:6.2f} | "
                f"EpTime={time.time() - episode_start:6.1f}s"
            )

    comfort_agent = None
    if include_comfort_baseline:
        comfort_agent = _train_comfort_td3(
            env_config,
            train_config,
            device,
            episodes=comfort_baseline_episodes or train_config.episodes,
        )

    print("\n=== 3. Benchmark comparison on fixed road C ===")
    road_env = QuarterCarPSCEnv(env_config)
    road_env.reset(seed=train_config.seed, options={"road_type": "C"})
    fixed_road = road_env.road_profile.copy()

    runs = {
        "Passive": rollout_controller("Passive", fixed_road, env_config),
        "PID": rollout_controller("PID", fixed_road, env_config),
        "LQR": rollout_controller("LQR", fixed_road, env_config, lqr=lqr),
        "Constrained RRL": rollout_controller(
            "Constrained RRL",
            fixed_road,
            env_config,
            lqr=lqr,
            agent=agent,
        ),
    }
    if comfort_agent is not None:
        runs["Comfort TD3"] = rollout_controller(
            "Comfort TD3",
            fixed_road,
            env_config,
            agent=comfort_agent,
        )
    histories = {name: run[0] for name, run in runs.items()}
    metrics = {name: run[1] for name, run in runs.items()}

    for name, metric in metrics.items():
        print(
            f"{name:16s} | Acc RMS={metric['acc_rms']:.4f} | "
            f"Def RMS={metric['def_rms']:.4f} | "
            f"Drive E={metric['energy_drive']:.2f} J | "
            f"Regen E={metric['energy_regen']:.2f} J | "
            f"Net E={metric['energy_net']:.2f} J | "
            f"Peak P={metric['peak_drive_power']:.1f} W | "
            f"Viol={metric['constraint_total']:.5f}"
        )

    _write_metrics(output_dir / "benchmark_metrics.csv", metrics)
    _plot_benchmark(output_dir / "benchmark.png", histories, metrics, env_config)
    torch.save(
        {
            "actor": agent.actor.state_dict(),
            "reward_critic": agent.reward_critic.state_dict(),
            "cost_critic": agent.cost_critic.state_dict(),
            "lagrange": agent.lagrange,
            "train_config": train_config,
            "env_config": env_config,
            "latest_train_metrics": latest_train_metrics,
        },
        output_dir / "constrained_td3_checkpoint.pt",
    )
    if comfort_agent is not None:
        torch.save(
            {
                "actor": comfort_agent.actor.state_dict(),
                "critic": comfort_agent.critic.state_dict(),
                "train_config": train_config,
                "env_config": env_config,
            },
            output_dir / "comfort_td3_checkpoint.pt",
        )
    print(f"\nSaved outputs to: {output_dir}")
    return metrics


def _comfort_reward(info: dict[str, float], env: QuarterCarPSCEnv) -> float:
    susp_ratio = abs(info["deflection"]) / max(env.limit_sus, 1e-6)
    tire_ratio = abs(info["tire_deflection"]) / max(env.cfg.tire_soft_limit, 1e-6)
    force_ratio = abs(info["force"]) / max(env.cfg.max_force, 1e-6)
    travel_penalty = max(0.0, susp_ratio - 1.0) ** 2
    tire_penalty = max(0.0, tire_ratio - 1.0) ** 2
    force_penalty = 0.005 * force_ratio**2
    return -(
        info["comfort_cost"]
        + 8.0 * travel_penalty
        + 2.0 * tire_penalty
        + force_penalty
    )


def _train_comfort_td3(
    env_config: EnvConfig,
    train_config: TrainConfig,
    device,
    episodes: int,
):
    print("\n=== 2. Training comfort-only pure TD3 baseline ===")
    env = QuarterCarPSCEnv(env_config)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    agent = TD3(state_dim, action_dim, env.cfg.max_force, train_config, device)
    buffer = ReplayBuffer(state_dim, action_dim, train_config.replay_size, device)

    total_timesteps = 0
    train_updates = 0
    rewards = []
    start_time = time.time()
    for episode in range(episodes):
        road_type = sample_training_road()
        obs, _ = env.reset(seed=train_config.seed + 10000 + episode, options={"road_type": road_type})
        done = False
        episode_reward = 0.0
        episode_energy = 0.0
        episode_start = time.time()

        while not done:
            total_timesteps += 1
            if total_timesteps < train_config.start_timesteps:
                action = np.random.uniform(-env.cfg.max_force, env.cfg.max_force)
            else:
                exploration_std = max(
                    train_config.exploration_floor,
                    train_config.exploration_scale * env.cfg.max_force * (0.997**episode),
                )
                action = float(
                    np.clip(
                        agent.select_action(obs)[0] + np.random.normal(0.0, exploration_std),
                        -env.cfg.max_force,
                        env.cfg.max_force,
                    )
                )

            next_obs, _, terminated, truncated, info = env.step([action])
            reward = _comfort_reward(info, env)
            done = terminated or truncated
            buffer.add(obs, [action], next_obs, reward, 0.0, done)
            obs = next_obs
            episode_reward += reward
            episode_energy += info["drive_power"] * env.cfg.dt

            if (
                buffer.size >= train_config.min_replay_size
                and total_timesteps >= train_config.start_timesteps
                and total_timesteps % train_config.train_every_steps == 0
            ):
                agent.train(buffer, train_config.batch_size)
                train_updates += 1

            if total_timesteps % train_config.progress_every_steps == 0:
                print(
                    f"[Comfort TD3] episode={episode + 1:03d}/{episodes} | "
                    f"step={total_timesteps:7d} | buffer={buffer.size:7d} | "
                    f"updates={train_updates:6d} | elapsed={time.time() - start_time:7.1f}s"
                )

        rewards.append(episode_reward)
        if (episode + 1) % train_config.print_every_episodes == 0 or episode == 0:
            print(
                f"Comfort TD3 Episode {episode + 1:03d}/{episodes} | "
                f"Road={road_type:<9} | Reward={episode_reward:9.2f} | "
                f"Avg20={float(np.mean(rewards[-20:])):9.2f} | "
                f"Energy={episode_energy:8.2f} J | "
                f"EpTime={time.time() - episode_start:6.1f}s"
            )

    return agent


def _write_metrics(path: Path, metrics: dict[str, dict[str, float]]):
    metric_keys = sorted(next(iter(metrics.values())).keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["controller", *metric_keys])
        for name, values in metrics.items():
            writer.writerow([name, *[values[key] for key in metric_keys]])


def _plot_benchmark(path: Path, histories, metrics, env_config: EnvConfig):
    time_axis = np.arange(len(next(iter(histories.values()))["acc"])) * env_config.dt
    fig, axs = plt.subplots(5, 1, figsize=(11, 20))

    for name, history in histories.items():
        axs[0].plot(time_axis, history["acc"], linewidth=1.1, label=name)
    axs[0].set_title("Body Acceleration")
    axs[0].set_ylabel("Acc (m/s^2)")
    axs[0].legend(loc="upper right")
    axs[0].grid(True)

    active_names = [name for name in ["PID", "LQR", "Constrained RRL", "Comfort TD3"] if name in histories]

    for name in active_names:
        axs[1].plot(time_axis, histories[name]["force"], linewidth=1.1, label=name)
    axs[1].set_title("Control Force")
    axs[1].set_ylabel("Force (N)")
    axs[1].legend(loc="upper right")
    axs[1].grid(True)

    for name, history in histories.items():
        axs[2].plot(time_axis, history["deflection"], linewidth=1.1, label=name)
    axs[2].hlines(
        [env_config.z_f_max * env_config.safe_factor, -env_config.z_f_max * env_config.safe_factor],
        0.0,
        time_axis[-1],
        colors="r",
        linestyles="dashed",
        label="Soft travel limit",
    )
    axs[2].set_title("Suspension Deflection")
    axs[2].set_ylabel("Deflection (m)")
    axs[2].legend(loc="upper right")
    axs[2].grid(True)

    for name in active_names:
        energy = np.cumsum(histories[name]["drive_power"]) * env_config.dt
        axs[3].plot(time_axis, energy, linewidth=1.3, label=name)
    axs[3].set_title("Cumulative Electrical Drive Energy")
    axs[3].set_ylabel("Energy (J)")
    axs[3].legend(loc="upper left")
    axs[3].grid(True)

    axs[4].set_title("Comfort-Energy Map")
    for name, metric in metrics.items():
        axs[4].scatter(metric["acc_rms"], metric["energy_drive"], s=120, label=name)
        axs[4].annotate(name, (metric["acc_rms"], metric["energy_drive"]))
    axs[4].set_xlabel("Acceleration RMS")
    axs[4].set_ylabel("Drive energy (J)")
    axs[4].grid(True)
    axs[4].legend(loc="best")

    plt.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
