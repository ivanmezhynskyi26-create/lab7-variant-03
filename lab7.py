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
    n = np.arange(N)  # Вектор часових відліків [0, 1, ..., N-1]
    k = n.reshape((N, 1))  # Стовпець частотних індексів для broadcast
    W = np.exp(-2j * np.pi * k * n / N)  # Формування матриці поворотних множників W_N^(k*n)
    return W @ x  # Матричне множення 

def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
    X_trunc = np.zeros_like(X, dtype=np.complex128)
    # Зберігаємо постійну складову (нульову частоту) та M симетричних гармонік
    X_trunc[0] = X[0]
    X_trunc[1:M+1] = X[1:M+1]  # Додатні частоти
    X_trunc[-M:] = X[-M:]  # Комплексно-спряжені від'ємні частоти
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
    # Розділення масиву на парні та непарні індекси («проріджування за часом»)
    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])  
    # Обчислення поворотних множників та об'єднання результатів  
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd
    return np.concatenate([even + factor, even - factor])

def build_visual_report(
    t: np.ndarray,
    x: np.ndarray,
    X: np.ndarray,
    M_values: np.ndarray,
    rmse_values: np.ndarray,
    M1: int,
    M2: int,
    M_opt: int,
    rmse_max: float,
    bench_text: str,
):
    N = x.size

    # Сітка графіків 
    mosaic = [
        ["osc",  "osc"],
        ["spec", "rmse"],
        ["spec", "hist"]
    ]
    fig, axs = plt.subplot_mosaic(
        mosaic,
        layout="constrained",
        gridspec_kw={"height_ratios": [1.1, 1, 1]}
    )
    fig.suptitle(
        "Результати спектрального аналізу сигналу ",
        fontsize=13, fontweight="bold"
    )

    # 1. Осцилограма сигналів 
    ax_osc = axs["osc"]
    x_m1 = idft_approx(X, M1)
    x_m2 = idft_approx(X, M2)
    x_opt = idft_approx(X, M_opt)

    # Отримання значень похибки RMSE для вибраних кількостей гармонік
    rmse_m1 = rmse_values[M1-1]
    rmse_m2 = rmse_values[M2-1]
    rmse_opt = rmse_values[M_opt-1]

    # Відображення зашумлених вимірів та відновлених кривих
    ax_osc.scatter(t, x, color="gray", alpha=0.45, s=12, label="Виміри датчика (з шумом)")
    ax_osc.plot(t, x_m1, linestyle="--", color="red", linewidth=1.3, label=f"M₁ = {M1} (RMSE = {rmse_m1:.2f} В)")
    ax_osc.plot(t, x_m2, linestyle="-.", color="orange", linewidth=1.3, label=f"M₂ = {M2} (RMSE = {rmse_m2:.2f} В)")
    ax_osc.plot(t, x_opt, linestyle="-", color="steelblue", linewidth=1.8, label=f"M_opt = {M_opt} (RMSE = {rmse_opt:.2f} В)")

    ax_osc.set_title("Часова область: виміряний сигнал та апроксимація рядом Фур'є")
    ax_osc.set_xlabel("Час t, с")
    ax_osc.set_ylabel("Напруга U, В")
    ax_osc.legend(loc="upper right", ncol=2, fontsize=8.5, framealpha=0.9)

    # 2. Амплітудний спектр сигналу (0–60 Гц) 
    ax_spec=axs["spec"]
    half_N=N//2
    freqs=np.fft.fftfreq(N, t[1]-t[0])[:half_N]
    amplitudes=(2.0/N) * np.abs(X[:half_N])  # Нормування амплітуд
    amplitudes[0]/=2.0  # Постійна складова (10.0 В на 0 Гц) не подвоюється

    ax_spec.bar(freqs, amplitudes, width=0.65, color="green", edgecolor="black", linewidth=0.5)

    # Пошук основної несучої гармоніки (без урахування постійної складової на 0 Гц)
    peak_idx = int(np.argmax(amplitudes[1:]) + 1)
    peak_freq = freqs[peak_idx]
    peak_amp = amplitudes[peak_idx]

    # Виноска зі стрілкою для основної гармоніки
    ax_spec.annotate(
        f"f₁ = {peak_freq:.0f} Гц\n(A = {peak_amp:.2f} В)",
        xy=(peak_freq, peak_amp),
        xytext=(peak_freq+6, peak_amp*1.15),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
        fontsize=8.5, fontweight="bold"
    )

    # Інформаційне вікно з результатами вимірювання швидкодії
    ax_spec.text(
        0.97, 0.96, bench_text,
        transform=ax_spec.transAxes,
        fontsize=8, verticalalignment="top", horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="lightgray", alpha=0.95)
    )

    ax_spec.set_title("Амплітудний спектр сигналу (0–60 Гц)")
    ax_spec.set_xlabel("Частота f, Гц")
    ax_spec.set_ylabel("Амплітуда A, В")
    ax_spec.set_xlim(-2, 62)
    ax_spec.set_ylim(0, amplitudes[0]*1.15)

    # 3. Залежність похибки RMSE від кількості гармонік M 
    ax_rmse = axs["rmse"]
    ax_rmse.plot(M_values, rmse_values, color="steelblue", linewidth=1.8, label="RMSE(M)")
    ax_rmse.axhline(rmse_max, color="gray", linestyle="--", linewidth=1.2, label=f"Поріг ({rmse_max:.2f} В)")
    ax_rmse.scatter([M_opt], [rmse_opt], color="crimson", zorder=5, s=35)

    # Анотація точки оптимальної кількості гармонік на графіку
    ax_rmse.annotate(
        f"M_opt = {M_opt}\n(RMSE = {rmse_opt:.4f} В)",
        xy=(M_opt, rmse_opt),
        xytext=(M_opt+15, rmse_opt*0.1),
        arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2),
        fontsize=8, fontweight="bold", color="crimson",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="mistyrose", edgecolor="lightcoral", alpha=0.9)
    )

    ax_rmse.set_yscale("log")  # Логарифмічний масштаб по осі Y для наочності спаду похибки
    ax_rmse.set_title("Похибка апроксимації залежно від кількості гармонік")
    ax_rmse.set_xlabel("Кількість гармонік M")
    ax_rmse.set_ylabel("RMSE, В (log)")
    ax_rmse.legend(loc="lower left", fontsize=8)

    # 4. Гістограма залишків при M_opt 
    ax_hist = axs["hist"]
    residuals = x - x_opt  # Різниця між вхідним сигналом та відновленим

    ax_hist.hist(residuals, bins=18, density=True, color="skyblue", edgecolor="white", alpha=0.85, label="Залишки e")

    # Побудова теоретичної кривої нормального розподілу поверх гістограми
    mu_res, std_res = np.mean(residuals), np.std(residuals)
    e_grid = np.linspace(residuals.min() - 0.05, residuals.max() + 0.05, 200)
    pdf_norm = (1.0 / (std_res * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((e_grid - mu_res) / std_res) ** 2)

    ax_hist.plot(
        e_grid, pdf_norm, color="crimson", linestyle="-", linewidth=1.8,
        label=f"N({mu_res:.2f}, {std_res:.2f}²)"
    )

    ax_hist.set_title(f"Розподіл залишків при M_opt = {M_opt}")
    ax_hist.set_xlabel("Похибка апроксимації e, В")
    ax_hist.set_ylabel("Щільність")
    ax_hist.legend(loc="upper right", fontsize=8)

    # Збереження та показ
    plt.savefig("fourier_analysis_report.png", dpi=300, bbox_inches="tight")
    plt.show()

def main():
    """Задання значень та перевірка працездатності"""
    variant=3
    N=256  # Кількість відліків
    T=1.0  # Тривалість вимірювання, секунди
    sigma=0.20  # Стандартне відхилення гаусового шуму, вольти
    rmse_max=0.22  # Гранично допустима похибка апроксимації, вольти
    M1=6  # Контрольна кількість гармонік №1
    M2=14  # Контрольна кількість гармонік №2

    # 1. Формування сигналу з нормальним шумом
    t=np.linspace(0, T, N, endpoint=False)
    rng=np.random.default_rng(seed=variant)
    x_clean=10.0+1.8*np.cos(2*np.pi*6*t)+0.6*np.cos(2*np.pi*18*t)
    noise=rng.normal(0.0, sigma, N)
    x=x_clean+noise

    # 2. Збереження даних у бінарний архів NumPy та перевірка цілісності зчитування
    np.savez("signal_data.npz", t=t, x=x)
    with np.load("signal_data.npz") as data:
        t_loaded= data["t"]
        x_loaded = data["x"]
    print(f"Масив t зчитано коректно: {np.allclose(t, t_loaded)}")
    print(f"Масив x зчитано коректно: {np.allclose(x, x_loaded)}")

    # 3. Верифікація власних алгоритмів ДПФ та ШПФ порівняно з бібліотечним np.fft.fft
    X_dft=dft_matrix(x_loaded)
    X_fft=fft_recursive(x_loaded)
    X_np=np.fft.fft(x_loaded)
    is_dft_ok=np.allclose(X_dft, X_np)
    is_fft_ok=np.allclose(X_fft, X_np)
    print(f"Пряме ДПФ (dft_matrix) == np.fft.fft: {is_dft_ok}")
    print(f"ШПФ (fft_recursive) == np.fft.fft: {is_fft_ok}")

    # 4. Тестування швидкодії (бенчмарк) на масиві з 1024 елементів
    x_1024=rng.random(1024)

    t0=time.perf_counter()
    dft_matrix(x_1024)
    t_dft=time.perf_counter()-t0

    t0=time.perf_counter()
    fft_recursive(x_1024)
    t_fft=time.perf_counter()-t0

    speedup=t_dft/t_fft  # Коефіцієнт прискорення ШПФ відносно ДПФ

    t0=time.perf_counter()
    np.fft.fft(x_1024)
    t_fft_p=time.perf_counter()-t0

    print(f"\nЧас ДПФ (N=1024): {t_dft*1000:.2f} мс")
    print(f"Час ШПФ (N=1024): {t_fft*1000:.2f} мс")
    print(f"Прискорення ШПФ:  у {speedup:.1f} разів")
    print(f"Еталонний час: {t_fft_p*1000:.2f} мс")

    # 5. Пошук оптимальної кількості гармонік M_opt 
    M_values = np.arange(1, N // 2 + 1)
    rmse_list = []
    for M in M_values:
        x_rec = idft_approx(X_fft, M)
        rmse=np.sqrt(np.mean((x - x_rec) ** 2))
        rmse_list.append(rmse)
    rmse_values = np.array(rmse_list)
    valid_M = M_values[rmse_values <= rmse_max]
    M_opt = valid_M[0]  # Мінімальне M, при якому похибка не перевищує поріг

    print(f"\nПохибка при {M1}:  {rmse_values[M1-1]:.4f}")
    print(f"Похибка при {M2}: {rmse_values[M2-1]:.4f}")
    print(f"Оптимальна кількість гармонік = {M_opt} (RMSE={rmse_values[M_opt-1]:.4f})")

    bench_text = (
        f"Верифікація та швидкодія (N = 1024):\n"
        f"• Збіг ДПФ з np.fft.fft: {is_dft_ok}\n"
        f"• Збіг ШПФ з np.fft.fft: {is_fft_ok}\n"
        f"• Час ДПФ: {t_dft*1000:.2f} мс | ШПФ: {t_fft*1000:.2f} мс\n"
        f"• Прискорення ШПФ: {speedup:.1f}×"
    )

    # 6. Побудова, відображення та збереження комплексного графічного звіту
    build_visual_report(
        t=t_loaded,
        x=x_loaded,
        X=X_fft,
        M_values=M_values,
        rmse_values=rmse_values,
        M1=M1,
        M2=M2,
        M_opt=M_opt,
        rmse_max=rmse_max,
        bench_text=bench_text,
    )
if __name__ == "__main__":
    main()