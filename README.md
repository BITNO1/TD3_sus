# suspension-td3

四分之一车辆主动悬架的 TD3 / 残差强化学习项目。

当前版本的目标不是让 TD3 从零替代传统控制器，而是让它在 LQR 基准控制上做小幅残差修正：

```text
minimize actuator energy
subject to ride comfort, suspension travel, and tire deformation constraints
```

## Main Changes

- 使用作动器功率近似：`P_mech = F_act * (z_s_dot - z_u_dot)`。
- 区分驱动功率、回收功率、铜损和净功率。
- TD3 增加 cost critic 和拉格朗日乘子，用于舒适性约束下节能。
- 默认残差动作限制为 `500 N`，避免 TD3 推翻 LQR 基准控制。
- reward 连续惩罚舒适性退化：`comfort_cost` 不再只作为超限约束。
- 平滑惩罚权重提高，并在 replay cost 中加入 `residual_force^2`。
- 增加 `Comfort TD3` 基线：动作直接输出总作动力，目标只考虑平顺性和安全边界，不考虑能耗。

## Structure

```text
suspension_td3/
  agents.py          # Constrained TD3
  config.py          # environment and training parameters
  controllers.py     # Passive / PID / LQR / residual controller helpers
  env.py             # quarter-car environment and energy model
  metrics.py         # RMS and rollout metrics
  networks.py        # actor and twin critic networks
  replay_buffer.py   # replay buffer with reward and cost
  training.py        # training, evaluation, plotting
scripts/
  train_constrained_td3.py
```

## Run

```bash
pip install -r requirements.txt
python scripts/train_constrained_td3.py --episodes 320 --duration 4.0 --output-dir outputs/constrained_td3
```

默认会同时训练 `Constrained RRL` 和 `Comfort TD3` 两个智能体，并在同一个固定 C 级路面上对比 Passive、PID、LQR、Constrained RRL、Comfort TD3。

如果只想训练约束节能版本：

```bash
python scripts/train_constrained_td3.py --episodes 320 --skip-comfort-baseline --output-dir outputs/constrained_td3
```

如果想让纯平顺性 TD3 少训练几轮，便于快速对比：

```bash
python scripts/train_constrained_td3.py --episodes 320 --comfort-baseline-episodes 120 --output-dir outputs/constrained_td3
```

快速冒烟测试：

```bash
python scripts/train_constrained_td3.py --episodes 3 --duration 0.5 --start-timesteps 50 --min-replay-size 64 --batch-size 32 --output-dir outputs/smoke
```

## Experiment Notes

先看固定 C 级路面的 `benchmark_metrics.csv`。如果 `Constrained RRL` 相比 LQR 的 `acc_rms` 接近、`energy_drive` 降低，说明残差节能策略有效；如果二者都变差，优先继续降低 `--residual-max-force`，再调 `--residual-cost-weight` 和 `--cost-limit`。
