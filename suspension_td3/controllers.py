import numpy as np
from scipy.linalg import solve_continuous_are


class LQRController:
    def __init__(self, env):
        cfg = env.cfg
        a_matrix = np.array(
            [
                [0.0, 1.0, 0.0, -1.0],
                [-cfg.ks / cfg.ms, -cfg.cs / cfg.ms, 0.0, cfg.cs / cfg.ms],
                [0.0, 0.0, 0.0, 1.0],
                [cfg.ks / cfg.mu, cfg.cs / cfg.mu, -cfg.kt / cfg.mu, -(cfg.cs + cfg.cu) / cfg.mu],
            ]
        )
        b_matrix = np.array([[0.0], [1.0 / cfg.ms], [0.0], [-1.0 / cfg.mu]])

        q_matrix = np.diag([10.0, 1000.0, 10.0, 1.0])
        r_matrix = np.array([[1e-4]])
        try:
            p_matrix = solve_continuous_are(a_matrix, b_matrix, q_matrix, r_matrix)
            self.k_gain = np.linalg.inv(r_matrix) @ b_matrix.T @ p_matrix
        except Exception:
            self.k_gain = np.zeros((1, 4))

    def compute(self, state) -> float:
        u = -self.k_gain @ state.reshape(-1, 1)
        return float(u[0, 0])


class SkyhookPID:
    def __init__(self, c_sky: float = 4000.0):
        self.c_sky = c_sky

    def compute(self, body_vel: float) -> float:
        return -self.c_sky * body_vel


def residual_lqr_force(env, lqr: LQRController, delta_force: float) -> float:
    u_lqr = lqr.compute(env.state)
    return float(np.clip(u_lqr + delta_force, -env.cfg.max_force, env.cfg.max_force))

