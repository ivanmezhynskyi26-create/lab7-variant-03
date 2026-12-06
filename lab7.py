import numpy as np
import matplotlib.pyplot as plt

# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x

def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
    # TODO: 1. Створити нульовий комплексний масив X_trunc такої ж форми, як X
    # TODO: 2. Перенести постійну складову X[0] та симетричні гармоніки [1:M+1] і [-M:]
    # TODO: 3. Виконати обернене перетворення і повернути дійсну частину (np.real)
    pass

def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    # TODO: Реалізувати базовий випадок (N <= 1) та рекурсивне розбиття на x[::2] і x[1::2]
    pass

def main():
    variant=3
    N=256
    T=1.0
    sigma=0.20

    t=np.linspace(0, T, N, endpoint=False)
    rng=np.random.default_rng(seed=variant)
    x_clean=10.0+1.8*np.cos(2*np.pi*6*t)+0.6*np.cos(2*np.pi*18*t)
    noise=rng.normal(0.0, sigma, N)
    x=x_clean+noise
    
    np.savez("signal_data.npz", t=t, x=x)
    with np.load("signal_data.npz") as data:
        t_loaded= data["t"]
        x_loaded = data["x"]
    print(f"Масив t зчитано коректно: {np.allclose(t, t_loaded)}")
    print(f"Масив x зчитано коректно: {np.allclose(x, x_loaded)}")

if __name__ == "__main__":
    main()