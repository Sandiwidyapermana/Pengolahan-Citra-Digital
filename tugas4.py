import cv2
import matplotlib.pyplot as plt
import numpy as np

FILE_CITRA_UTAMA = 'Tugas4/Aku2.jpg'
FILE_CITRA_KEDUA = 'Tugas4/Aku1.jpg'
FILE_CITRA_KETIGA = 'Tugas4/Aku3.jpg'

try:
    img_bgr = cv2.imread(FILE_CITRA_UTAMA)
    if img_bgr is None:
        raise FileNotFoundError(f"File citra utama '{FILE_CITRA_UTAMA}' tidak ditemukan.")

    gray_original = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    img_2_bgr = cv2.imread(FILE_CITRA_KEDUA)
    img_3_bgr = cv2.imread(FILE_CITRA_KETIGA)
    
    img_2_rgb = cv2.cvtColor(img_2_bgr, cv2.COLOR_BGR2RGB) if img_2_bgr is not None else None
    img_3_rgb = cv2.cvtColor(img_3_bgr, cv2.COLOR_BGR2RGB) if img_3_bgr is not None else None

except FileNotFoundError as e:
    print(f"ERROR: {e}")
    exit()

gray_equalized = cv2.equalizeHist(gray_original)

def plot_histogram(ax, data, color, title):
    hist, bins = np.histogram(data.ravel(), 256, [0, 256])
    ax.bar(bins[:-1], hist, width=1, color=color, edgecolor=color)
    ax.set_title(title)
    ax.set_xlim([0, 255])
    ax.grid(True)
    ax.set_xlabel('Intensitas')
    ax.set_ylabel('Jumlah Piksel')

# Menggunakan ukuran figure yang lebih tinggi untuk 3 baris
plt.figure(figsize=(14, 15)) 
plt.suptitle(f"Perbaikan Kualitas Citra (Histogram Equalization) dan Citra Tambahan", fontsize=16)

# --- Baris 1: Citra Asli & Hasil Equalization ---
plt.subplot(3, 2, 1)
plt.imshow(gray_original, cmap='gray')
plt.title("Citra Grayscale Asli")
plt.axis('off')

plt.subplot(3, 2, 2)
plt.imshow(gray_equalized, cmap='gray')
plt.title("Citra Hasil Equalization")
plt.axis('off')

# --- Baris 2: Histogram Asli & Hasil Equalization ---
ax_hist_original = plt.subplot(3, 2, 3)
plot_histogram(ax_hist_original, gray_original, 'k', "Histogram Asli")

ax_hist_equalized = plt.subplot(3, 2, 4)
plot_histogram(ax_hist_equalized, gray_equalized, 'k', "Histogram Hasil Equalization")

# --- Baris 3: Citra Tambahan ---
# Citra 1 Tambahan
plt.subplot(3, 2, 5)
if img_2_rgb is not None:
    plt.imshow(img_2_rgb)
    plt.title(FILE_CITRA_KEDUA)
else:
    plt.text(0.5, 0.5, f"File {FILE_CITRA_KEDUA} tidak ditemukan.", ha='center', va='center')
    plt.title(f"Gagal Memuat: {FILE_CITRA_KEDUA}")
plt.axis('off')

# Citra 2 Tambahan
plt.subplot(3, 2, 6)
if img_3_rgb is not None:
    plt.imshow(img_3_rgb)
    plt.title(FILE_CITRA_KETIGA)
else:
    plt.text(0.5, 0.5, f"File {FILE_CITRA_KETIGA} tidak ditemukan.", ha='center', va='center')
    plt.title(f"Gagal Memuat: {FILE_CITRA_KETIGA}")
plt.axis('off')

plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.show()