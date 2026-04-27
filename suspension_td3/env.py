import numpy as np
import gymnasium as gym
from gymnasium import spaces

from suspension_td3.config import EnvConfig


class QuarterCarPSCEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | None = None):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.limit_sus = self.cfg.z_f_max * self.cfg.safe_factor
        self.max_steps = int(self.cfg.duration / self.cfg.dt)

        self.action_space = spaces.Box(
            low=np.array([-self.cfg.max_force], dtype=np.float32),
            high=np.array([self.cfg.max_force], dtype=np.float32),
            dtype=np.float32,
        )
        high = np.inf * np.ones(9, dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        self.state = np.zeros(4, dtype=np.float32)
        self.road_profile = np.zeros(self.max_steps + 1, dtype=np.float32)
        self.steps = 0
        self.last_u = 0.0
        self.last_acc = 0.0

    def _generate_road(self, road_type: str = "Composite") -> np.ndarray:
        gq_map = {"A": 16e-6, "B": 64e-6, "C": 256e-6, "E": 4096e-6}
        road_profile = np.zeros(self.max_steps + 1, dtype=np.float32)
        segment = max(self.max_steps // 3, 1)
        current_z = 0.0

        for i in range(self.max_steps):
            if road_type == "Composite":
                grade = "A" if i < segment else ("C" if i < 2 * segment else "B")
            else:
                grade = road_type

            sigma = np.sqrt(gq_map.get(grade, gq_map["C"]) * self.cfg.speed)
            white_noise = np.random.normal(0.0, 1.0)
            z_dot = (
                -2.0 * np.pi * 0.1 * self.cfg.speed * current_z
                + 2.0 * np.pi * sigma * white_noise
            )
            current_z += z_dot * self.cfg.dt
            road_profile[i] = current_z

        return road_profile

    def _build_obs(self, zs_dd: float) -> np.ndarray:
        x1, x2, x3, x4 = self.state
        rel_vel = x2 - x4
        obs = np.array(
            [
                zs_dd / 10.0,
                x2 / 1.5,
                x1 / 0.1,
                rel_vel / 1.5,
                x3 / 0.05,
                x4 / 1.5,
                self.last_u / self.cfg.max_force,
                self.last_acc / 10.0,
                self.steps / max(self.max_steps, 1),
            ],
            dtype=np.float32,
        )
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        options = options or {}
        self.state = np.zeros(4, dtype=np.float32)
        self.steps = 0
        self.last_u = 0.0
        self.last_acc = 0.0
        self.road_profile = self._generate_road(options.get("road_type", "Composite"))
        return self._build_obs(0.0), {"road_type": options.get("road_type", "Composite")}

    def step(self, action):
        u = float(np.clip(action[0], -self.cfg.max_force, self.cfg.max_force))
        delta_u = u - self.last_u

        x1, x2, x3, x4 = self.state
        zr = self.road_profile[self.steps]
        zr_next = self.road_profile[min(self.steps + 1, self.max_steps - 1)]
        zr_dot = (zr_next - zr) / self.cfg.dt
        v_rel = x2 - x4

        zs_dd = (-self.cfg.ks * x1 - self.cfg.cs * v_rel + u) / self.cfg.ms
        zu_dd = (
            self.cfg.ks * x1
            + self.cfg.cs * v_rel
            - self.cfg.kt * x3
            - self.cfg.cu * (x4 - zr_dot)
            - u
        ) / self.cfg.mu

        x1_new = x1 + v_rel * self.cfg.dt
        x2_new = x2 + zs_dd * self.cfg.dt
        x3_new = x3 + (x4 - zr_dot) * self.cfg.dt
        x4_new = x4 + zu_dd * self.cfg.dt
        self.state = np.array([x1_new, x2_new, x3_new, x4_new], dtype=np.float32)
        self.steps += 1

        energy = self._energy_terms(u, v_rel)
        comfort_cost = (zs_dd / self.cfg.acc_ref) ** 2
        comfort_limit = (self.cfg.comfort_acc_limit / self.cfg.acc_ref) ** 2
        comfort_violation = max(0.0, comfort_cost - comfort_limit)

        susp_ratio = abs(x1_new) / max(self.limit_sus, 1e-6)
        tire_ratio = abs(x3_new) / max(self.cfg.tire_soft_limit, 1e-6)
        force_ratio = abs(u) / max(self.cfg.force_soft_limit, 1e-6)
        travel_violation = max(0.0, susp_ratio - 1.0) ** 2
        tire_violation = max(0.0, tire_ratio - 1.0) ** 2
        force_violation = max(0.0, force_ratio - 1.0) ** 2

        smoothness_cost = ((delta_u / self.cfg.dt) / self.cfg.rate_ref) ** 2
        force_effort_cost = (u / max(self.cfg.max_force, 1e-6)) ** 2
        energy_cost = (energy["drive_power"] + 0.15 * energy["loss_power"]) / self.cfg.power_ref
        reward = -(
            energy_cost
            + self.cfg.comfort_reward_weight * comfort_cost
            + self.cfg.smoothness_reward_weight * smoothness_cost
            + self.cfg.force_reward_weight * force_effort_cost
        )
        constraint_cost = (
            comfort_violation
            + 4.0 * travel_violation
            + 1.5 * tire_violation
            + 0.2 * force_violation
        )

        terminated = self.steps >= self.max_steps
        failed = abs(x1_new) > 0.15 or np.isnan(zs_dd) or np.isnan(energy["elec_power"])
        if failed:
            terminated = True
            reward -= 50.0
            constraint_cost += 20.0

        self.last_u = u
        self.last_acc = float(zs_dd)
        obs = self._build_obs(zs_dd)
        info = {
            "zs_dd": float(zs_dd),
            "force": float(u),
            "v_rel": float(v_rel),
            "deflection": float(x1_new),
            "tire_deflection": float(x3_new),
            "comfort_cost": float(comfort_cost),
            "comfort_violation": float(comfort_violation),
            "constraint_cost": float(constraint_cost),
            "smoothness_cost": float(smoothness_cost),
            "force_effort_cost": float(force_effort_cost),
            **energy,
        }
        return obs, float(reward), terminated, False, info

    def _energy_terms(self, force: float, rel_velocity: float) -> dict[str, float]:
        p_mech = force * rel_velocity
        current = force / max(self.cfg.k_e, 1e-6)
        p_loss = (current**2) * self.cfg.r_coil

        if p_mech >= 0.0:
            p_elec = (p_mech / self.cfg.eta_act) + p_loss
            p_regen = 0.0
        else:
            p_elec = (p_mech * self.cfg.eta_gen) + p_loss
            p_regen = max(-p_mech * self.cfg.eta_gen - p_loss, 0.0)

        return {
            "mech_power": float(p_mech),
            "elec_power": float(p_elec),
            "drive_power": float(max(p_elec, 0.0)),
            "regen_power": float(p_regen),
            "loss_power": float(p_loss),
        }
