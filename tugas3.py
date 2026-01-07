import cv2
import matplotlib.pyplot as plt
import numpy as np

FILE_CITRA = 'Tugas3/Aku2.jpg'
MAX_PIXEL_COUNT = 10000

try:
    img_bgr = cv2.imread(FILE_CITRA)
    if img_bgr is None:
        raise FileNotFoundError(f"File citra '{FILE_CITRA}' tidak ditemukan.")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    B, G, R = cv2.split(img_bgr)
    Gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

except FileNotFoundError as e:
    print(f"ERROR: {e}")
    exit()

zeros = np.zeros_like(R)
Red = cv2.merge([zeros, zeros, R])
Green = cv2.merge([zeros, G, zeros])
Blue = cv2.merge([B, zeros, zeros])

def plot_histogram(ax, data, color, title):
    hist, bins = np.histogram(data.ravel(), 256, [0, 256])
    ax.bar(bins[:-1], hist, width=1, color=color, edgecolor=color)
    ax.set_title(title)
    ax.set_xlim([0, 255])
    ax.set_ylim([0, MAX_PIXEL_COUNT])
    ax.grid(True)
    ax.set_xlabel('Intensitas Warna')
    ax.set_ylabel('Jumlah Piksel')

plt.figure(figsize=(15, 18))
plt.suptitle(f"Analisis Histogram Citra: {FILE_CITRA}", fontsize=18)

plt.subplot(5, 2, 1)
plt.imshow(img_rgb)
plt.title("A1. Citra RGB")
plt.axis('off')

ax_rgb_hist = plt.subplot(5, 2, 2)
plot_histogram(ax_rgb_hist, R, 'r', 'A2. Histogram Gabungan RGB')
plot_histogram(ax_rgb_hist, G, 'g', 'A2. Histogram Gabungan RGB')
plot_histogram(ax_rgb_hist, B, 'b', 'A2. Histogram Gabungan RGB')

plt.subplot(5, 2, 3)
plt.imshow(cv2.cvtColor(Red, cv2.COLOR_BGR2RGB))
plt.title("B1. Kanal Merah")
plt.axis('off')

ax_r_hist = plt.subplot(5, 2, 4)
plot_histogram(ax_r_hist, R, 'r', 'B2. Histogram Kanal Merah')

plt.subplot(5, 2, 5)
plt.imshow(cv2.cvtColor(Green, cv2.COLOR_BGR2RGB))
plt.title("C1. Kanal Hijau")
plt.axis('off')

ax_g_hist = plt.subplot(5, 2, 6)
plot_histogram(ax_g_hist, G, 'g', 'C2. Histogram Kanal Hijau')

plt.subplot(5, 2, 7)
plt.imshow(cv2.cvtColor(Blue, cv2.COLOR_BGR2RGB))
plt.title("D1. Kanal Biru")
plt.axis('off')

ax_b_hist = plt.subplot(5, 2, 8)
plot_histogram(ax_b_hist, B, 'b', 'D2. Histogram Kanal Biru')

plt.subplot(5, 2, 9)
plt.imshow(Gray, cmap='gray')
plt.title("E1. Citra Grayscale")
plt.axis('off')

ax_gray_hist = plt.subplot(5, 2, 10)
plot_histogram(ax_gray_hist, Gray, [0.5, 0.5, 0.5], 'E2. Histogram Grayscale')
ax_gray_hist.set_ylim([0, 8000])

plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.show()