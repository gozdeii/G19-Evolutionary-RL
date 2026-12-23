
import csv
import json
import os

from evorl.reward import REWARD_SPACE, make_potential
from evorl.baselines import BUDGET
from evorl.ga import ga_search
from evorl.train import fitness
from evorl.evaluate import measure


def reward_fitness(genes):
    """Evaluate reward weights using the default Q-learning parameters."""
    potential = make_potential(genes)
    return fitness({}, potential=potential)


def main():
    os.makedirs("results", exist_ok=True)

    print("Reward evolution basliyor...")
    print("Search space:", REWARD_SPACE)
    print("Evaluation budget:", BUDGET)

    # 1. Run Genetic Algorithm
    best_genes, best_score, history = ga_search(
        REWARD_SPACE,
        reward_fitness,
        budget=BUDGET,
        seed=0
    )

    print("\nEn iyi reward agirliklari:")
    print(best_genes)
    print("En iyi training fitness:", best_score)
    print("Gerceklesen degerlendirme sayisi:", len(history))

    # 2. Save GA search history
    history_path = "results/search_history_reward.csv"

    with open(history_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["generation"] + list(REWARD_SPACE.keys()) + ["train_fitness"]
        )

        for generation, genes, score in history:
            writer.writerow(
                [generation]
                + [genes[key] for key in REWARD_SPACE]
                + [score]
            )

    print("Search history kaydedildi:", history_path)

    # 3. Evaluate the best reward function on test maps
    best_potential = make_potential(best_genes)

    print("\nTest evaluation basliyor...")
    runs, summary = measure(
        "reward",
        {},
        potential=best_potential
    )

    print("\nTest evaluation tamamlandi.")
    print("Test sonucu:", summary)

    # 4. Save the best reward weights
    params_path = "results/best_params.json"

    if os.path.exists(params_path):
        with open(params_path, "r", encoding="utf-8") as f:
            saved_params = json.load(f)
    else:
        saved_params = {}

    saved_params["reward"] = best_genes

    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(saved_params, f, indent=4)

    print("\nEn iyi reward parametreleri kaydedildi:", params_path)
    print("Reward evolution tamamlandi!")


if __name__ == "__main__":
    main()
