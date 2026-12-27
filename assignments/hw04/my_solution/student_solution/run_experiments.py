import subprocess
import sys
from pathlib import Path


def main():
    methods = ["reinforce", "actor_critic"]
    seeds = [0, 1, 2]
    max_steps = 500_000

    main_path = Path(__file__).resolve().parent / "main.py"

    experiment_count = 0
    total_experiments = len(methods) * len(seeds)

    for method in methods:
        for seed in seeds:

            experiment_count += 1

            print(
                f"\n{'=' * 60}\n"
                f"Experiment {experiment_count}/{total_experiments}\n"
                f"Method: {method}\n"
                f"Seed: {seed}\n"
                f"Steps: {max_steps}\n"
                f"{'=' * 60}",
                flush=True
            )

            subprocess.run(
                [
                    sys.executable,
                    str(main_path),
                    "--method", method,
                    "--seed", str(seed),
                    "--max-steps", str(max_steps),
                    "--no-show"
                ],
                check=True
            )

    print("\nAll experiments completed successfully.")


if __name__ == "__main__":
    main()