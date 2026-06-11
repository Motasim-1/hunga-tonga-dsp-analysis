import numpy as np
import matplotlib.pyplot as plt

# --- last data ---
data = np.load("filtered_outputs.npz")
orig = data["data"]
Y1, Y2, Y3 = data["y1"], data["y2"], data["y3"]

lats, lons, dt = data["lats"], data["lons"], data["dt"]

# velg stasjon nr. 0 (du kan endre til f.eks. 5 eller 100)
i = 6
fs = 1.0 / dt[i]  # sampling frequency
N = Y1.shape[1]
t = np.arange(N) / fs  # tidsakse i sekunder

# last originalsignal også (trenger data_collection lagret på samme måte)
x = orig[i]  # original trace for samme stasjon

# --- plott ---
plt.figure(figsize=(12, 8))

plt.subplot(4, 1, 1)
plt.plot(t[:2000], x[:2000], label="Original", color="black")
plt.title("Original")
plt.grid(True)

plt.subplot(4, 1, 2)
plt.plot(t[:2000], Y1[i, :2000], label="LP-filtered", color="orange")
plt.title("y1 = LP-filter")
plt.grid(True)

plt.subplot(4, 1, 3)
plt.plot(t[:2000], Y2[i, :2000], label="BP-filtered", color="green")
plt.title("y2 = BP-filter")
plt.grid(True)

plt.subplot(4, 1, 4)
plt.plot(t[:2000], Y3[i, :2000], label="HP-filtered", color="red")
plt.title("y3 = HP-filter")
plt.grid(True)

plt.tight_layout()
plt.show()
