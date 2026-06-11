import numpy as np
import matplotlib.pyplot as plt
from data_loader import parse

# --- FIR impulse responses copied from provided MATLAB snippets ---
h1 = np.array(
    [
        9.3102e-04,
        -1.2991e-18,
        -1.1771e-03,
        -8.9350e-04,
        1.1279e-03,
        2.3259e-03,
        -3.0497e-18,
        -3.7419e-03,
        -2.8954e-03,
        3.5886e-03,
        7.1273e-03,
        -6.7002e-18,
        -1.0473e-02,
        -7.7679e-03,
        9.2793e-03,
        1.7882e-02,
        -1.0958e-17,
        -2.5342e-02,
        -1.8731e-02,
        2.2575e-02,
        4.4596e-02,
        -1.4316e-17,
        -7.1659e-02,
        -6.0472e-02,
        9.2253e-02,
        3.0157e-01,
        3.9980e-01,
        3.0157e-01,
        9.2253e-02,
        -6.0472e-02,
        -7.1659e-02,
        -1.4316e-17,
        4.4596e-02,
        2.2575e-02,
        -1.8731e-02,
        -2.5342e-02,
        -1.0958e-17,
        1.7882e-02,
        9.2793e-03,
        -7.7679e-03,
        -1.0473e-02,
        -6.7002e-18,
        7.1273e-03,
        3.5886e-03,
        -2.8954e-03,
        -3.7419e-03,
        -3.0497e-18,
        2.3259e-03,
        1.1279e-03,
        -8.9350e-04,
        -1.1771e-03,
        -1.2991e-18,
        9.3102e-04,
    ],
    dtype=float,
)

h2 = np.array(
    [
        6.8867e-04,
        -1.0409e-18,
        -8.7071e-04,
        -1.6144e-04,
        2.4454e-03,
        4.3979e-03,
        2.9653e-03,
        1.8510e-04,
        1.9464e-03,
        9.1274e-03,
        1.2922e-02,
        5.3683e-03,
        -6.4293e-03,
        -6.1213e-03,
        7.3124e-03,
        1.0978e-02,
        -1.3170e-02,
        -4.5946e-02,
        -4.7642e-02,
        -1.5176e-02,
        -2.2060e-03,
        -5.5677e-02,
        -1.3549e-01,
        -1.3111e-01,
        1.6668e-02,
        2.2307e-01,
        3.2035e-01,
        2.2307e-01,
        1.6668e-02,
        -1.3111e-01,
        -1.3549e-01,
        -5.5677e-02,
        -2.2060e-03,
        -1.5176e-02,
        -4.7642e-02,
        -4.5946e-02,
        -1.3170e-02,
        1.0978e-02,
        7.3124e-03,
        -6.1213e-03,
        -6.4293e-03,
        5.3683e-03,
        1.2922e-02,
        9.1274e-03,
        1.9464e-03,
        1.8510e-04,
        2.9653e-03,
        4.3979e-03,
        2.4454e-03,
        -1.6144e-04,
        -8.7071e-04,
        -1.0409e-18,
        6.8867e-04,
    ],
    dtype=float,
)

h3 = np.array(
    [
        -2.4366e-04,
        -2.6135e-19,
        3.0807e-04,
        7.3294e-04,
        1.3147e-03,
        2.0667e-03,
        2.9630e-03,
        3.9300e-03,
        4.8428e-03,
        5.5289e-03,
        5.7792e-03,
        5.3643e-03,
        4.0571e-03,
        1.6578e-03,
        -1.9803e-03,
        -6.9275e-03,
        -1.3160e-02,
        -2.0549e-02,
        -2.8859e-02,
        -3.7759e-02,
        -4.6838e-02,
        -5.5636e-02,
        -6.3672e-02,
        -7.0487e-02,
        -7.5676e-02,
        -7.8923e-02,
        9.2033e-01,
        -7.8923e-02,
        -7.5676e-02,
        -7.0487e-02,
        -6.3672e-02,
        -5.5636e-02,
        -4.6838e-02,
        -3.7759e-02,
        -2.8859e-02,
        -2.0549e-02,
        -1.3160e-02,
        -6.9275e-03,
        -1.9803e-03,
        1.6578e-03,
        4.0571e-03,
        5.3643e-03,
        5.7792e-03,
        5.5289e-03,
        4.8428e-03,
        3.9300e-03,
        2.9630e-03,
        2.0667e-03,
        1.3147e-03,
        7.3294e-04,
        3.0807e-04,
        -2.6135e-19,
        -2.4366e-04,
    ],
    dtype=float,
)


def stem(ax, x, y, **kwargs):
    """Simple stem plot without markers connected to zero."""
    ax.vlines(x, 0, y, **kwargs)
    ax.plot(x, y, "o", ms=3)


# --- plot ---
fig, axes = plt.subplots(3, 1, figsize=(9, 7), constrained_layout=True)
for ax, h, title in zip(axes, [h1, h2, h3], [r"$h_1[n]$", r"$h_2[n]$", r"$h_3[n]$"]):
    n = np.arange(len(h))
    stem(ax, n, h, linewidth=1.2)
    ax.set_xlabel("n")
    ax.set_ylabel("amplitude")
    ax.grid(True, alpha=0.3)
    ax.set_title(title)

plt.show()


# 2b
def conv_direct(x, h, ylen_choice=1):
    """
    Direct (non-FFT) convolution matching MATLAB's definition.
    ylen_choice: 1 -> full (len(x)+len(h)-1), 0 -> 'same' length as x
    """
    x = np.asarray(x, float).ravel()
    h = np.asarray(h, float).ravel()
    M, N = len(x), len(h)
    y_full = np.zeros(M + N - 1, dtype=float)

    # k = 0..M+N-2 (0-based)
    for k in range(M + N - 1):
        # j = max(0, k-(N-1)) .. min(k, M-1)
        j_start = max(0, k - (N - 1))
        j_end = min(k, M - 1)
        acc = 0.0
        for j in range(j_start, j_end + 1):
            acc += x[j] * h[k - j]
        y_full[k] = acc

    if ylen_choice == 1:
        return y_full
    # 'same' as x: center like MATLAB/NumPy
    pad = (N - 1) // 2
    return y_full[pad : pad + M]


# toy signal and one of your FIRs
x_toy = np.array([0, 0, 1, 2, 1, 0, 0], dtype=float)
h_toy = np.array([0.25, 0.5, 0.25], dtype=float)  # simple 3-tap smoother

# reference using NumPy
y_full_ref = np.convolve(x_toy, h_toy, mode="full")
y_same_ref = np.convolve(x_toy, h_toy, mode="same")

# our implementation
y_full = conv_direct(x_toy, h_toy, ylen_choice=1)
y_same = conv_direct(x_toy, h_toy, ylen_choice=0)

print("full equal? ", np.allclose(y_full, y_full_ref))
print("same equal? ", np.allclose(y_same, y_same_ref))

# example for one station trace x (1D numpy array)
y1 = conv_direct(x_toy, h1, ylen_choice=0)  # LP/BP/HP depending on your h1
y2 = conv_direct(x_toy, h2, ylen_choice=0)
y3 = conv_direct(x_toy, h3, ylen_choice=0)

# Quick randomized check
rng = np.random.default_rng(0)
x_rand = rng.standard_normal(200)
h_rand = rng.standard_normal(15)
assert np.allclose(conv_direct(x_rand, h_rand, 1), np.convolve(x_rand, h_rand, "full"))
assert np.allclose(conv_direct(x_rand, h_rand, 0), np.convolve(x_rand, h_rand, "same"))


def fir_group_delay_seconds(h, fs):
    return ((len(h) - 1) / 2.0) / fs


def conv_same(x, h):
    return conv_direct(x, h, 0)


def conv_full(x, h):
    return conv_direct(x, h, 1)


def conv_valid(x, h):
    y = np.convolve(np.asarray(x, float), np.asarray(h, float), mode="valid")
    return y


def dtft(h, N, fs, centered=True):
    """
    Sample the DTFT H(e^{jω}) of h[n] at N points.
    Returns complex H and frequency axis f (Hz).
    """
    h = np.asarray(h, float)
    H = np.fft.fft(h, n=N)  # zero-padded FFT -> DTFT samples
    if centered:
        H = np.fft.fftshift(H)
        f = np.linspace(-fs / 2, fs / 2, N, endpoint=False)
    else:
        f = np.linspace(0.0, fs, N, endpoint=False)
    return H, f


# Example: get two-sided DTFT of h1
data_collection, times_collection, lats, lons, dt = parse()
fs = float(1.0 / dt[0])
N = 8192
H1, f = dtft(h1, N, fs, centered=True)
H2, f = dtft(h2, N, fs, centered=True)
H3, f = dtft(h3, N, fs, centered=True)

N = 8192  # number of frequency samples (dense grid)
H1, f1 = dtft(h1, N, fs, centered=True)
H2, f2 = dtft(h2, N, fs, centered=True)
H3, f3 = dtft(h3, N, fs, centered=True)

plt.figure(figsize=(9, 5))

plt.plot(f1, 20 * np.log10(np.abs(H1) + 1e-12), label=r"$H_1$", linewidth=1.6)
plt.plot(f2, 20 * np.log10(np.abs(H2) + 1e-12), label=r"$H_2$", linewidth=1.6)
plt.plot(f3, 20 * np.log10(np.abs(H3) + 1e-12), label=r"$H_3$", linewidth=1.6)

plt.xlim(0, fs / 2)  # show 0..Nyquist
plt.ylim(-80, 5)  # limit in dB (adjust as needed)
plt.xlabel("Frequency [Hz]")
plt.ylabel("Magnitude [dB]")
plt.title("Magnitude responses of h1, h2, h3 (dB scale)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

if __name__ == "__main__":
    # optional self-test with dummy numbers (does NOT use dt)
    fs_test = 1.0
    h_test = [1, 0, -1]
    H, f = dtft(h_test, N=16, fs=fs_test, centered=True)
    print("DTFT test ok:", len(H), "points")
