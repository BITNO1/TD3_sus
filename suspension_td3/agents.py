import copy

import torch
import torch.nn.functional as F
import torch.optim as optim

from suspension_td3.config import TrainConfig
from suspension_td3.networks import Actor, TwinCritic


class ConstrainedTD3:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float,
        config: TrainConfig,
        device,
    ):
        self.device = device
        self.cfg = config
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config.actor_lr)

        self.reward_critic = TwinCritic(state_dim, action_dim).to(device)
        self.reward_critic_target = copy.deepcopy(self.reward_critic)
        self.reward_critic_optimizer = optim.Adam(self.reward_critic.parameters(), lr=config.critic_lr)

        self.cost_critic = TwinCritic(state_dim, action_dim).to(device)
        self.cost_critic_target = copy.deepcopy(self.cost_critic)
        self.cost_critic_optimizer = optim.Adam(self.cost_critic.parameters(), lr=config.critic_lr)

        self.max_action = max_action
        self.policy_noise = 0.12 * max_action
        self.noise_clip = 0.35 * max_action
        self.policy_freq = 2
        self.total_it = 0
        self.lagrange = float(config.initial_lagrange)

    def select_action(self, state):
        state_tensor = torch.as_tensor(state.reshape(1, -1), device=self.device, dtype=torch.float32)
        return self.actor(state_tensor).cpu().data.numpy().flatten()

    def train(self, replay_buffer, batch_size: int = 128) -> dict[str, float]:
        self.total_it += 1
        state, action, next_state, reward, cost, not_done = replay_buffer.sample(batch_size)

        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)

            target_r1, target_r2 = self.reward_critic_target(next_state, next_action)
            target_reward_q = reward + not_done * self.cfg.discount * torch.min(target_r1, target_r2)

            target_c1, target_c2 = self.cost_critic_target(next_state, next_action)
            target_cost_q = cost + not_done * self.cfg.discount * torch.max(target_c1, target_c2)

        current_r1, current_r2 = self.reward_critic(state, action)
        reward_loss = F.mse_loss(current_r1, target_reward_q) + F.mse_loss(current_r2, target_reward_q)
        self.reward_critic_optimizer.zero_grad()
        reward_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.reward_critic.parameters(), max_norm=1.0)
        self.reward_critic_optimizer.step()

        current_c1, current_c2 = self.cost_critic(state, action)
        cost_loss = F.mse_loss(current_c1, target_cost_q) + F.mse_loss(current_c2, target_cost_q)
        self.cost_critic_optimizer.zero_grad()
        cost_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.cost_critic.parameters(), max_norm=1.0)
        self.cost_critic_optimizer.step()

        mean_step_cost = float(cost.mean().item())
        self.lagrange = min(
            self.cfg.max_lagrange,
            max(0.0, self.lagrange + self.cfg.lagrange_lr * (mean_step_cost - self.cfg.cost_limit)),
        )

        metrics = {
            "reward_loss": float(reward_loss.item()),
            "cost_loss": float(cost_loss.item()),
            "lagrange": float(self.lagrange),
            "mean_step_cost": mean_step_cost,
        }

        if self.total_it % self.policy_freq == 0:
            actor_action = self.actor(state)
            reward_value = self.reward_critic.q1(state, actor_action)
            cost_q1, cost_q2 = self.cost_critic(state, actor_action)
            conservative_cost = torch.max(cost_q1, cost_q2)
            actor_loss = (-reward_value + self.lagrange * conservative_cost).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
            self.actor_optimizer.step()
            metrics["actor_loss"] = float(actor_loss.item())

            self._soft_update(self.reward_critic, self.reward_critic_target)
            self._soft_update(self.cost_critic, self.cost_critic_target)
            self._soft_update(self.actor, self.actor_target)

        return metrics

    def _soft_update(self, source, target):
        for param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(self.cfg.tau * param.data + (1.0 - self.cfg.tau) * target_param.data)


class TD3:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: float,
        config: TrainConfig,
        device,
    ):
        self.device = device
        self.cfg = config
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=config.actor_lr)

        self.critic = TwinCritic(state_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=config.critic_lr)

        self.max_action = max_action
        self.policy_noise = 0.12 * max_action
        self.noise_clip = 0.35 * max_action
        self.policy_freq = 2
        self.total_it = 0

    def select_action(self, state):
        state_tensor = torch.as_tensor(state.reshape(1, -1), device=self.device, dtype=torch.float32)
        return self.actor(state_tensor).cpu().data.numpy().flatten()

    def train(self, replay_buffer, batch_size: int = 128) -> dict[str, float]:
        self.total_it += 1
        state, action, next_state, reward, _, not_done = replay_buffer.sample(batch_size)

        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-self.max_action, self.max_action)
            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = reward + not_done * self.cfg.discount * torch.min(target_q1, target_q2)

        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        metrics = {"comfort_critic_loss": float(critic_loss.item())}
        if self.total_it % self.policy_freq == 0:
            actor_loss = -self.critic.q1(state, self.actor(state)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
            self.actor_optimizer.step()
            metrics["comfort_actor_loss"] = float(actor_loss.item())

            self._soft_update(self.critic, self.critic_target)
            self._soft_update(self.actor, self.actor_target)

        return metrics

    def _soft_update(self, source, target):
        for param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.copy_(self.cfg.tau * param.data + (1.0 - self.cfg.tau) * target_param.data)
