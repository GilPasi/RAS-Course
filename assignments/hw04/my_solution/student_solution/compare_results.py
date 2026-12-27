import csv
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METHODS = ["reinforce", "actor_critic"]
SEEDS = [0, 1, 2]
MAX_STEPS = 500_000

METHOD_NAMES = {
    "reinforce": "Vanilla REINFORCE",
    "actor_critic": "REINFORCE with Baseline"
}

INPUT_DIR = (
    Path(__file__).resolve().parent / "build/hw04"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parent / "results"
)


def read_csv(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def save_csv(rows, path):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)


def load_experiment(method, seed):
    path = (
        INPUT_DIR
        / method
        / f"seed_{seed}"
        / f"steps_{MAX_STEPS}"
    )

    training = read_csv(path / "training_logs.csv")
    evaluation = read_csv(path / "evaluation_logs.csv")

    with open(path / "metadata.json") as file:
        metadata = json.load(file)

    steps = np.array([
        int(row["total_steps"])
        for row in training
    ])

    returns = np.array([
        float(row["episode_return"])
        for row in training
    ])

    initial_returns = np.array([
        float(row["episode_return"])
        for row in evaluation
        if row["phase"] == "initial"
    ])

    final_returns = np.array([
        float(row["episode_return"])
        for row in evaluation
        if row["phase"] == "final"
    ])

    expected_steps = np.arange(
        1000, MAX_STEPS + 1, 1000
    )

    if not np.array_equal(steps, expected_steps):
        raise ValueError(
            f"Unexpected training steps: {method}, seed {seed}"
        )

    if len(initial_returns) != 10 or len(final_returns) != 10:
        raise ValueError(
            f"Incomplete evaluation: {method}, seed {seed}"
        )

    if not all(
        np.isfinite(values).all()
        for values in [returns, initial_returns, final_returns]
    ):
        raise ValueError(
            f"Non-finite returns: {method}, seed {seed}"
        )

    destination = (
        OUTPUT_DIR / "raw" / method / f"seed_{seed}"
    )

    destination.mkdir(parents=True, exist_ok=True)

    for filename in [
        "training_logs.csv",
        "evaluation_logs.csv",
        "metadata.json"
    ]:
        shutil.copy2(
            path / filename,
            destination / filename
        )

    return {
        "steps": steps,
        "returns": returns,
        "initial_returns": initial_returns,
        "final_returns": final_returns,
        "training_seconds": metadata["training_seconds"]
    }


def calculate_statistics(experiments):
    seed_statistics = []
    method_statistics = []

    for method in METHODS:
        initial_means = []
        final_means = []
        runtimes = []

        for seed in SEEDS:
            experiment = experiments[method][seed]

            initial = experiment["initial_returns"]
            final = experiment["final_returns"]

            initial_mean = np.mean(initial)
            final_mean = np.mean(final)

            initial_means.append(initial_mean)
            final_means.append(final_mean)

            runtimes.append(
                experiment["training_seconds"]
            )

            seed_statistics.append({
                "method": method,
                "seed": seed,
                "initial_mean": initial_mean,
                "initial_std": np.std(initial, ddof=1),
                "final_mean": final_mean,
                "final_std": np.std(final, ddof=1),
                "improvement": final_mean - initial_mean,
                "training_seconds": experiment["training_seconds"]
            })

        method_statistics.append({
            "method": method,
            "initial_mean": np.mean(initial_means),
            "initial_std": np.std(initial_means, ddof=1),
            "final_mean": np.mean(final_means),
            "final_std": np.std(final_means, ddof=1),
            "improvement": (
                np.mean(final_means) - np.mean(initial_means)
            ),
            "mean_training_seconds": np.mean(runtimes),
            "std_training_seconds": np.std(runtimes, ddof=1)
        })

    return seed_statistics, method_statistics


def moving_average(values, window=10):
    return np.convolve(
        values,
        np.ones(window) / window,
        mode="valid"
    )


def plot_training_comparison(experiments):
    plt.figure(figsize=(11, 6))

    window = 10

    for method in METHODS:

        curves = np.stack([
            moving_average(
                experiments[method][seed]["returns"],
                window
            )
            for seed in SEEDS
        ])

        steps = experiments[method][0]["steps"][window - 1:]

        mean = curves.mean(axis=0)
        std = curves.std(axis=0, ddof=1)

        line, = plt.plot(
            steps,
            mean,
            label=METHOD_NAMES[method]
        )

        plt.fill_between(
            steps,
            mean - std,
            mean + std,
            color=line.get_color(),
            alpha=0.2
        )

    plt.xlabel("Environment steps")
    plt.ylabel("Episode return")
    plt.title("Training comparison - Swimmer-v5")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "training_comparison.png",
        dpi=200
    )

    plt.close()


def plot_evaluation_comparison(statistics):
    plt.figure(figsize=(9, 6))

    x = np.arange(len(METHODS))
    width = 0.35

    initial_means = [
        row["initial_mean"] for row in statistics
    ]

    initial_stds = [
        row["initial_std"] for row in statistics
    ]

    final_means = [
        row["final_mean"] for row in statistics
    ]

    final_stds = [
        row["final_std"] for row in statistics
    ]

    plt.bar(
        x - width / 2,
        initial_means,
        width,
        yerr=initial_stds,
        capsize=5,
        label="Before training"
    )

    plt.bar(
        x + width / 2,
        final_means,
        width,
        yerr=final_stds,
        capsize=5,
        label="After training"
    )

    plt.xticks(
        x,
        [METHOD_NAMES[method] for method in METHODS]
    )

    plt.ylabel("Mean evaluation return")
    plt.title("Policy evaluation - Mean and SD across seeds")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "evaluation_comparison.png",
        dpi=200
    )

    plt.close()


def print_statistics(statistics):
    print("\nFinal experiment results")
    print("=" * 60)

    for row in statistics:

        print(f"\n{METHOD_NAMES[row['method']]}")

        print(
            f"Initial return: "
            f"{row['initial_mean']:.2f} +/- "
            f"{row['initial_std']:.2f}"
        )

        print(
            f"Final return: "
            f"{row['final_mean']:.2f} +/- "
            f"{row['final_std']:.2f}"
        )

        print(
            f"Improvement: "
            f"{row['improvement']:.2f}"
        )

        print(
            f"Mean training time: "
            f"{row['mean_training_seconds']:.2f} seconds"
        )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    experiments = {}

    for method in METHODS:
        experiments[method] = {}

        for seed in SEEDS:
            experiments[method][seed] = load_experiment(
                method, seed
            )

    seed_statistics, method_statistics = (
        calculate_statistics(experiments)
    )

    save_csv(
        seed_statistics,
        OUTPUT_DIR / "seed_statistics.csv"
    )

    save_csv(
        method_statistics,
        OUTPUT_DIR / "method_statistics.csv"
    )

    plot_training_comparison(experiments)

    plot_evaluation_comparison(method_statistics)

    print_statistics(method_statistics)

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()