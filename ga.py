from typing import Optional

import numpy as np

from mkp import evaluate, repair


def select_parents(population: np.ndarray, scores: np.ndarray, n_parents: int,
                   tournament_size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Турнирный отбор: из tournament_size случайных решений родителем становится лучшее.
    Возвращает таблицу (n_parents, n). Одно решение может быть выбрано несколько раз.
    """
    winner_ids = []
    for _ in range(n_parents):
        candidate_ids = rng.choice(len(population), size=tournament_size, replace=False)
        best_position = np.argmax(scores[candidate_ids])
        winner_ids.append(candidate_ids[best_position])

    return population[winner_ids]


def crossover(parents: np.ndarray, crossover_rate: float, rng: np.random.Generator) -> np.ndarray:
    """
    Одноточечный кроссинговер: соседние родители (0 и 1, 2 и 3, ...) обмениваются хвостами.
    С вероятностью 1 - crossover_rate пара переходит в потомки без изменений.
    """
    children = parents.copy()
    n_items = parents.shape[1]

    for i in range(0, len(parents) - 1, 2):
        if rng.random() < crossover_rate:
            cut = rng.integers(1, n_items)
            children[i, cut:] = parents[i + 1, cut:]
            children[i + 1, cut:] = parents[i, cut:]

    return children


def mutate(children: np.ndarray, mutation_rate: float, rng: np.random.Generator) -> np.ndarray:
    """
    Битовая мутация: каждый ген с вероятностью mutation_rate меняется на противоположный.
    """
    is_flipped = rng.random(children.shape) < mutation_rate
    return np.where(is_flipped, 1 - children, children)


def select_survivors(population: np.ndarray, scores: np.ndarray, children: np.ndarray,
                     child_scores: np.ndarray, n_survivors: int,
                     remove_copies: bool) -> tuple[np.ndarray, np.ndarray]:
    """Оставляет лучших среди родителей и потомков. Может убрать одинаковые решения."""
    everyone = np.concatenate([population, children])
    all_scores = np.concatenate([scores, child_scores])

    if remove_copies:
        _, first_ids = np.unique(everyone, axis=0, return_index=True)
        everyone = everyone[first_ids]
        all_scores = all_scores[first_ids]

    best_ids = np.argsort(-all_scores, kind="stable")[:n_survivors]
    return everyone[best_ids], all_scores[best_ids]


def measure_diversity(population: np.ndarray) -> float:
    """
    Разнообразие популяции: средняя доля генов, которыми различаются два случайных решения.
    Около 0.5 у случайной популяции, 0 — все решения одинаковы.
    """
    ones_share = population.mean(axis=0)
    return np.mean(2 * ones_share * (1 - ones_share))


def run_ga(profits: np.ndarray, weights: np.ndarray, capacities: np.ndarray,
           population_size: int = 50, n_generations: int = 1000, tournament_size: int = 2,
           crossover_rate: float = 0.9, mutation_rate: Optional[float] = None,
           penalty_coef: float = 100, use_repair: bool = False, keep_parents: bool = False,
           remove_copies: bool = False, seed: int = 0) -> dict:
    """
    Генетический алгоритм. Без дополнительных настроек это классический вариант с элитизмом.
    Если mutation_rate не задан, у потомка меняется в среднем один ген.
    Возвращает лучшее решение, его оценку, допустимость и историю по поколениям.
    """
    rng = np.random.default_rng(seed)
    n_items = len(profits)
    if mutation_rate is None:
        mutation_rate = 1 / n_items

    children = rng.integers(0, 2, size=(population_size, n_items))
    population = np.empty((0, n_items), dtype=int)
    scores = np.empty(0)
    n_evaluations = 0
    history = {"evaluations": [], "best": [], "median": [], "diversity": []}

    for _ in range(n_generations):
        if use_repair:
            children = repair(children, profits, weights, capacities)

        child_scores = evaluate(children, profits, weights, capacities, penalty_coef)
        n_evaluations += population_size

        if keep_parents:
            population, scores = select_survivors(population, scores, children, child_scores,
                                                  population_size, remove_copies)
        else:
            population, scores = children, child_scores

        leader_id = np.argmax(scores)
        best_solution = population[leader_id].copy()
        best_score = scores[leader_id]

        history["evaluations"].append(n_evaluations)
        history["best"].append(best_score)
        history["median"].append(np.median(scores))
        history["diversity"].append(measure_diversity(population))

        parents = select_parents(population, scores, population_size, tournament_size, rng)
        children = crossover(parents, crossover_rate, rng)
        children = mutate(children, mutation_rate, rng)
        if not keep_parents:
            children[0] = best_solution

    is_feasible = bool(np.all(weights @ best_solution <= capacities))
    return {"solution": best_solution, "score": best_score,
            "feasible": is_feasible, "history": history}
