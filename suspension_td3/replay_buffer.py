import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, state_dim: int, action_dim: int, max_size: int, device):
        self.ptr = 0
        self.size = 0
        self.max_size = max_size
        self.device = device

        self.state = np.zeros((max_size, state_dim), dtype=np.float32)
        self.action = np.zeros((max_size, action_dim), dtype=np.float32)
        self.next_state = np.zeros((max_size, state_dim), dtype=np.float32)
        self.reward = np.zeros((max_size, 1), dtype=np.float32)
        self.cost = np.zeros((max_size, 1), dtype=np.float32)
        self.not_done = np.zeros((max_size, 1), dtype=np.float32)

    def add(self, state, action, next_state, reward: float, cost: float, done: bool):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.cost[self.ptr] = cost
        self.not_done[self.ptr] = 1.0 - float(done)
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int):
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.state[indices], device=self.device),
            torch.as_tensor(self.action[indices], device=self.device),
            torch.as_tensor(self.next_state[indices], device=self.device),
            torch.as_tensor(self.reward[indices], device=self.device),
            torch.as_tensor(self.cost[indices], device=self.device),
            torch.as_tensor(self.not_done[indices], device=self.device),
        )

