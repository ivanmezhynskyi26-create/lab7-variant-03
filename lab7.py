import time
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
    X_trunc = np.zeros_like(X, dtype=np.complex128)
    X_trunc[0] = X[0]
    X_trunc[1:M+1] = X[1:M+1]
    X_trunc[-M:] = X[-M:]
    N = X.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W_inv = np.exp(2j * np.pi * k * n / N) / N
    x_rec = W_inv @ X_trunc
    return np.real(x_rec)

def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    N = x.size
    if N <= 1:
        return x.astype(np.complex128)
    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])    
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + factor, even - factor])

def main():
    variant=3
    N=256
    T=1.0
    sigma=0.20
    rmse_max=0.22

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
    
    X_dft=dft_matrix(x_loaded)
    X_fft=fft_recursive(x_loaded)
    X_np=np.fft.fft(x_loaded)
    is_dft_ok=np.allclose(X_dft, X_np)
    is_fft_ok=np.allclose(X_fft, X_np)
    print(f"Пряме ДПФ (dft_matrix) == np.fft.fft: {is_dft_ok}")
    print(f"ШПФ (fft_recursive) == np.fft.fft: {is_fft_ok}")

    x_1024=rng.random(1024)

    t0=time.perf_counter()
    dft_matrix(x_1024)
    t_dft=time.perf_counter()-t0

    t0=time.perf_counter()
    fft_recursive(x_1024)
    t_fft=time.perf_counter()-t0

    speedup=t_dft/t_fft

    t0=time.perf_counter()
    np.fft.fft(x_1024)
    t_fft_p=time.perf_counter()-t0

    print(f"\nЧас ДПФ (N=1024): {t_dft*1000:.2f} мс")
    print(f"Час ШПФ (N=1024): {t_fft*1000:.2f} мс")
    print(f"Прискорення ШПФ:  у {speedup:.1f} разів")
    print(f"Еталонний час: {t_fft_p*1000:.2f} мс")

    M_values = np.arange(1, N // 2 + 1)
    rmse_list = []
    for M in M_values:
        x_rec = idft_approx(X_fft, int(M))
        rmse=np.sqrt(np.mean((x - x_rec) ** 2))
        rmse_list.append(rmse)
    rmse_values = np.array(rmse_list)
    valid_M = M_values[rmse_values <= rmse_max]
    M_opt = int(valid_M[0])

    print(f"\nПохибка при M1=6:  {rmse_values[5]:.4f}")
    print(f"Похибка при M2=14: {rmse_values[13]:.4f}")
    print(f"Оптимальна кількість гармонік = {M_opt} (RMSE={rmse_values[M_opt-1]:.4f})")

if __name__ == "__main__":
    main()