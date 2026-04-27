from dataclasses import dataclass


@dataclass
class EnvConfig:
    ms: float = 365.0
    mu: float = 42.5
    ks: float = 24000.0
    kt: float = 350000.0
    cs: float = 2100.0
    cu: float = 1000.0

    k_e: float = 150.0
    r_coil: float = 2.5
    eta_act: float = 0.85
    eta_gen: float = 0.85

    dt: float = 0.001
    duration: float = 4.0
    speed: float = 20.0
    z_f_max: float = 0.1
    safe_factor: float = 0.65
    tire_soft_limit: float = 0.035
    max_force: float = 2500.0
    force_soft_limit: float = 2000.0

    acc_ref: float = 3.0
    power_ref: float = 900.0
    rate_ref: float = 250000.0
    comfort_acc_limit: float = 1.15
    comfort_reward_weight: float = 0.15
    smoothness_reward_weight: float = 0.20
    force_reward_weight: float = 0.02


@dataclass
class TrainConfig:
    seed: int = 42
    episodes: int = 320
    start_timesteps: int = 4000
    min_replay_size: int = 2048
    batch_size: int = 128
    train_every_steps: int = 4
    progress_every_steps: int = 2000
    print_every_episodes: int = 5
    residual_max_force: float = 500.0
    exploration_floor: float = 80.0
    exploration_scale: float = 0.20
    residual_cost_weight: float = 0.03
    replay_size: int = 1_000_000

    discount: float = 0.99
    tau: float = 0.005
    actor_lr: float = 1e-4
    critic_lr: float = 5e-4
    lagrange_lr: float = 5e-3
    initial_lagrange: float = 3.0
    max_lagrange: float = 80.0
    cost_limit: float = 0.01
