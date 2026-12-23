import numpy as np

from ga import measure_diversity
from mkp import evaluate, repair


def update_velocities(positions: np.ndarray, velocities: np.ndarray, personal_bests: np.ndarray,
                      global_best: np.ndarray, inertia_weight: float, cognitive_coef: float,
                      social_coef: float, max_velocity: float,
                      rng: np.random.Generator) -> np.ndarray:
    """Новая скорость = старая скорость + тяга к своему рекорду + тяга к рекорду роя."""
    rand_cognitive = rng.random(positions.shape)
    rand_social = rng.random(positions.shape)

    new_velocities = (inertia_weight * velocities
                      + cognitive_coef * rand_cognitive * (personal_bests - positions)
                      + social_coef * rand_social * (global_best - positions))

    return np.clip(new_velocities, -max_velocity, max_velocity)


def update_positions(velocities: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Чем больше скорость, тем чаще бит равен 1."""
    probability_of_one = 1 / (1 + np.exp(-velocities))
    return (rng.random(velocities.shape) < probability_of_one).astype(int)


def run_pso(profits: np.ndarray, weights: np.ndarray, capacities: np.ndarray,
            n_particles: int = 50, n_iterations: int = 1000, inertia_weight: float = 1.0,
            cognitive_start: float = 2.0, cognitive_end: float = 2.0,
            social_start: float = 2.0, social_end: float = 2.0, max_velocity: float = 4.0,
            penalty_coef: float = 100, use_repair: bool = False, seed: int = 0) -> dict:
    """
    Бинарный PSO. Без дополнительных настроек это классический вариант.
    Возвращает такой же словарь, как run_ga.
    """
    rng = np.random.default_rng(seed)
    n_items = len(profits)

    positions = rng.integers(0, 2, size=(n_particles, n_items))
    velocities = rng.uniform(-1, 1, size=(n_particles, n_items))
    personal_bests = positions.copy()
    personal_scores = np.full(n_particles, -np.inf)
    n_evaluations = 0
    history = {"evaluations": [], "best": [], "median": [], "diversity": []}

    for iteration in range(n_iterations):
        if use_repair:
            positions = repair(positions, profits, weights, capacities)

        scores = evaluate(positions, profits, weights, capacities, penalty_coef)
        n_evaluations += n_particles

        is_improved = scores > personal_scores
        personal_bests[is_improved] = positions[is_improved]
        personal_scores[is_improved] = scores[is_improved]

        leader_id = np.argmax(personal_scores)
        global_best = personal_bests[leader_id].copy()
        best_score = personal_scores[leader_id]

        history["evaluations"].append(n_evaluations)
        history["best"].append(best_score)
        history["median"].append(np.median(scores))
        history["diversity"].append(measure_diversity(positions))

        progress = iteration / n_iterations
        cognitive_coef = cognitive_start + (cognitive_end - cognitive_start) * progress
        social_coef = social_start + (social_end - social_start) * progress

        velocities = update_velocities(positions, velocities, personal_bests, global_best,
                                       inertia_weight, cognitive_coef, social_coef,
                                       max_velocity, rng)
        positions = update_positions(velocities, rng)

    is_feasible = bool(np.all(weights @ global_best <= capacities))
    return {"solution": global_best, "score": best_score,
            "feasible": is_feasible, "history": history}
