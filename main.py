from typing import Optional

import numpy as np
import matplotlib.pyplot as plt


# Постоянная Планка со штрихом, Дж·с
HBAR = 1.054_571_817e-34
# Масса электрона, кг (будем считать эффективную массу равной ей)
M_E = 9.109_383_56e-31
# 1 электрон-вольт в джоулях
EV = 1.602_176_634e-19

# Ширина ямы (период в уравнении Кронига–Пенни), м
A = 1.0e-9  # 1 нм

# Список значений параметра P, который задаёт прозрачность барьеров
# P = 0  -> свободный электрон
# P >> 1 -> почти непроницаемые стены ямы
P_LIST = [0.0, 5.0, 50.0]

# Диапазон по x = alpha * a
X_MIN = -20.0
X_MAX = 20.0
N_POINTS = 40001


def sin_over_x(x: np.ndarray) -> np.ndarray:
    """
    sin(x)/x для массива x,
    корректно обрабатывая точку x = 0 по пределу -> 1.
    """
    y = np.ones_like(x)
    mask = x != 0.0
    y[mask] = np.sin(x[mask]) / x[mask]
    return y


def kronig_penny_F(x: np.ndarray, P: float) -> np.ndarray:
    """
    Функция F(x; P) = cos(x) + P * sin(x)/x
    для упрощённого уравнения Кронига–Пенни.
    x = alpha * a.
    """
    return np.cos(x) + P * sin_over_x(x)


def find_allowed_intervals(x: np.ndarray,
                           F: np.ndarray,
                           tol: float = 1.0,
                           eps: float = 1e-6) -> list[tuple[float, float]]:
    """
    Находит интервалы x, на которых |F(x)| <= tol + eps.
    Эти интервалы соответствуют разрешённым зонам по x = alpha * a.
    """
    mask = np.abs(F) <= (tol + eps)
    intervals: list[tuple[float, float]] = []

    if not np.any(mask):
        return intervals

    in_segment = False
    start: Optional[float] = None

    for i in range(len(x)):
        if mask[i] and not in_segment:
            in_segment = True
            start = x[i]
        elif (not mask[i]) and in_segment:
            end = x[i - 1]
            if start is not None and end > start:
                intervals.append((start, end))
            in_segment = False
            start = None

    if in_segment and start is not None:
        end = x[-1]
        if end > start:
            intervals.append((start, end))

    return intervals


def x_interval_to_energy(interval: tuple[float, float]) -> tuple[float, float]:
    """
    Переводит интервал по x = alpha * a в интервал энергий (E1, E2) в эВ.
    alpha = x / a
    E = (hbar^2 * alpha^2) / (2 m) = (hbar^2 / (2 m a^2)) * x^2
    """
    x1, x2 = interval
    prefactor = (HBAR ** 2) / (2.0 * M_E * A ** 2) / EV  # эВ на (x^2)
    E1 = prefactor * x1 ** 2
    E2 = prefactor * x2 ** 2
    return E1, E2


def print_bands_for_P(P: float,
                      x: np.ndarray,
                      F: np.ndarray) -> None:
    """
    Печатает интервалы разрешённых зон по энергии для данного P.
    """
    intervals_all = find_allowed_intervals(x, F)

    if P == 0.0:
        print("P = 0.0 (свободный электрон): запрещённых зон нет, "
              "вся ось энергий разрешена.")
        return

    positive_intervals: list[tuple[float, float]] = []
    for x_left, x_right in intervals_all:
        positive_intervals.append((x_left, x_right))

    if not positive_intervals:
        print(f"P = {P:.3g}: разрешённых интервалов по условию |F|<=1 не найдено "
              f"в диапазоне x ∈ [{X_MIN}, {X_MAX}].")
        return

    print(f"P = {P:.3g}: разрешённые зоны в рассматриваемом диапазоне:")

    for idx, interval_x in enumerate(positive_intervals, start=1):
        E1, E2 = x_interval_to_energy(interval_x)
        print(f"  Зона {idx}: x ∈ [{interval_x[0]:.3f}, {interval_x[1]:.3f}] "
              f"-> E ∈ [{E1:.3f}, {E2:.3f}] эВ")


def infinite_well_levels(num_levels: int = 4) -> list[tuple[int, float]]:
    """
    Энергетические уровни электрона в потенциальной яме ширины A.
    Формула:
        E_n = (hbar^2 * pi^2 * n^2) / (2 m A^2)
    """
    levels: list[tuple[int, float]] = []
    prefactor = (HBAR ** 2 * np.pi ** 2) / (2.0 * M_E * A ** 2) / EV
    for n in range(1, num_levels + 1):
        En = prefactor * n ** 2
        levels.append((n, En))
    return levels


def plot_F_for_P(x: np.ndarray,
                 F: np.ndarray,
                 P: float) -> None:
    """
    Рисует график F(x; P), горизонтальные прямые y = ±1
    и полупрозрачно выделяет разрешённые зоны (|F| <= 1).
    Масштаб по оси y зажимается до [-5, 5].
    """
    intervals_x = find_allowed_intervals(x, F)

    plt.figure(figsize=(8, 4))
    plt.plot(x, F, label=f"F(x; P={P:g})")
    plt.axhline(1.0, linestyle="--", linewidth=1.0, label="y = ±1")
    plt.axhline(-1.0, linestyle="--", linewidth=1.0)

    shaded_label_added = False
    for x_left, x_right in intervals_x:
        mask = (x >= x_left) & (x <= x_right)
        if not np.any(mask):
            continue
        if not shaded_label_added:
            plt.fill_between(
                x[mask],
                -1.0,
                1.0,
                alpha=0.2,
                label="разрешённая зона (|F|≤1)",
            )
            shaded_label_added = True
        else:
            plt.fill_between(
                x[mask],
                -1.0,
                1.0,
                alpha=0.2,
            )

    plt.ylim(-5.0, 7.0)

    plt.xlabel(r"$x = \alpha a$")
    plt.ylabel(r"$F(x; P) = \cos x + P \dfrac{\sin x}{x}$")
    if P == 0.0:
        plt.title("Случай свободного электрона (P = 0)")
    elif P >= 40.0:
        plt.title("Случай почти непроницаемых стенок ямы (большой P)")
    else:
        plt.title(f"Промежуточное значение прозрачности барьера (P = {P:g})")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main() -> None:
    x = np.linspace(X_MIN, X_MAX, N_POINTS)

    print("Энергетические уровни электрона в потенциальной яме ширины a = "
          f"{A:.2e} м:")
    levels = infinite_well_levels(num_levels=4)
    for n, En in levels:
        print(f"  n = {n}: E_n = {En:.3f} эВ")
    print()

    for P in P_LIST:
        F = kronig_penny_F(x, P)
        print_bands_for_P(P, x, F)
        print()
        plot_F_for_P(x, F, P)


if __name__ == "__main__":
    main()
