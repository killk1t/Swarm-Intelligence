import numpy as np


def load_instance(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Читает из файла задачу о многомерном рюкзаке (n предметов, m ограничений).
    Возвращает profits (n,), weights (m, n), capacities (m,) и best_known.
    """
    with open(path) as file:
        numbers = np.array(file.read().split(), dtype=int)

    n_items, n_constraints, best_known = numbers[:3].tolist()

    profits_end = 3 + n_items
    weights_end = profits_end + n_constraints * n_items
    expected_count = weights_end + n_constraints
    assert len(numbers) == expected_count, (
        f"В файле {len(numbers)} чисел, а должно быть {expected_count}"
    )

    profits = numbers[3:profits_end]
    weights = numbers[profits_end:weights_end].reshape(n_constraints, n_items)
    capacities = numbers[weights_end:]

    return profits, weights, capacities, best_known


def evaluate(population: np.ndarray, profits: np.ndarray, weights: np.ndarray,
             capacities: np.ndarray, penalty_coef: float = 100) -> np.ndarray:
    """
    Оценивает решения: прибыль минус штраф за превышение вместимостей.
    population (N, n) состоит из 0 и 1, одна строка — одно решение. Возвращает N оценок.
    """
    solution_profit = population @ profits  
    loads = population @ weights.T  

    overloads = np.maximum(0, loads - capacities)  
    total_overload = overloads.sum(axis=-1) 

    return solution_profit - penalty_coef * total_overload


def repair(population: np.ndarray, profits: np.ndarray, weights: np.ndarray,
           capacities: np.ndarray) -> np.ndarray:
    """Убирает худшие предметы, пока решение не поместится, потом добавляет лучшие."""
    repaired = population.copy()
    loads = repaired @ weights.T

    limit_shares = (weights.T / capacities).sum(axis=1)
    utility = profits / limit_shares
    worst_to_best = np.argsort(utility)

    for item in worst_to_best:
        is_too_heavy = np.any(loads > capacities, axis=1)
        is_removed = (repaired[:, item] == 1) & is_too_heavy
        repaired[is_removed, item] = 0
        loads[is_removed] -= weights[:, item]

    for item in worst_to_best[::-1]:
        has_room = np.all(loads + weights[:, item] <= capacities, axis=1)
        is_added = (repaired[:, item] == 0) & has_room
        repaired[is_added, item] = 1
        loads[is_added] += weights[:, item]

    return repaired
