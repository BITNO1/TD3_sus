import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from suspension_td3.config import EnvConfig, TrainConfig
from suspension_td3.training import train_constrained_td3


def parse_args():
    parser = argparse.ArgumentParser(description="Train constrained TD3 for active suspension.")
    parser.add_argument("--episodes", type=int, default=320)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cost-limit", type=float, default=0.01)
    parser.add_argument("--comfort-acc-limit", type=float, default=1.15)
    parser.add_argument("--residual-max-force", type=float, default=500.0)
    parser.add_argument("--residual-cost-weight", type=float, default=0.03)
    parser.add_argument("--start-timesteps", type=int, default=4000)
    parser.add_argument("--min-replay-size", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--skip-comfort-baseline", action="store_true")
    parser.add_argument("--comfort-baseline-episodes", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/constrained_td3"))
    return parser.parse_args()


def main():
    args = parse_args()
    env_config = EnvConfig(duration=args.duration, comfort_acc_limit=args.comfort_acc_limit)
    train_config = TrainConfig(
        seed=args.seed,
        episodes=args.episodes,
        cost_limit=args.cost_limit,
        residual_max_force=args.residual_max_force,
        residual_cost_weight=args.residual_cost_weight,
        start_timesteps=args.start_timesteps,
        min_replay_size=args.min_replay_size,
        batch_size=args.batch_size,
    )
    train_constrained_td3(
        env_config,
        train_config,
        args.output_dir,
        include_comfort_baseline=not args.skip_comfort_baseline,
        comfort_baseline_episodes=args.comfort_baseline_episodes,
    )


if __name__ == "__main__":
    main()
