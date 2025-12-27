"""
تمرین 1: خواندن و استخراج ویژگی‌های سیگنال گفتار
Part 1: Reading and Extracting Speech Signal Features
"""

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy import signal
from scipy.linalg import solve_toeplitz
import warnings
warnings.filterwarnings('ignore')

# تنظیمات برای نمایش فارسی
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (15, 10)

def extract_lpc(signal_data, order=13):
    """
    استخراج ضرایب LPC
    Extract LPC coefficients
    """
    # استفاده از روش autocorrelation
    autocorr = np.correlate(signal_data, signal_data, mode='full')
    autocorr = autocorr[len(autocorr)//2:]
    
    # استفاده از Levinson-Durbin recursion
    if len(autocorr) > order:
        lpc_coeffs = np.zeros(order + 1)
        lpc_coeffs[0] = 1.0
        
        error = autocorr[0]
        if error <= 0:
            return np.ones(order + 1)
        
        for i in range(1, order + 1):
            reflection = 0
            for j in range(i):
                reflection -= lpc_coeffs[j] * autocorr[i - j]
            reflection /= error
            
            for j in range(i // 2 + 1):
                temp = lpc_coeffs[j] + reflection * lpc_coeffs[i - j]
                lpc_coeffs[i - j] = lpc_coeffs[i - j] + reflection * lpc_coeffs[j]
                lpc_coeffs[j] = temp
            
            error = error * (1 - reflection * reflection)
            lpc_coeffs[i] = reflection
        
        return lpc_coeffs
    else:
        return np.ones(order + 1)

def extract_plp(signal_data, sr, order=13):
    """
    استخراج ویژگی‌های PLP (Perceptual Linear Prediction)
    Extract PLP features
    """
    # محاسبه طیف توان
    fft = np.fft.rfft(signal_data)
    power_spectrum = np.abs(fft) ** 2
    
    # تبدیل به فرکانس‌های bark
    freqs = np.fft.rfftfreq(len(signal_data), 1/sr)
    bark_scale = 6 * np.arcsinh(freqs / 600)
    
    # فیلتر کردن با فیلتر bark
    bark_filtered = np.interp(bark_scale, np.linspace(0, bark_scale.max(), len(power_spectrum)), power_spectrum)
    
    # تبدیل به دامنه
    amplitude = np.sqrt(bark_filtered)
    
    # تبدیل به دامنه ادراکی (compression)
    perceptual_amplitude = amplitude ** 0.33
    
    # تبدیل معکوس FFT
    perceptual_signal = np.fft.irfft(perceptual_amplitude)
    
    # استخراج LPC از سیگنال ادراکی
    lpc_coeffs = extract_lpc(perceptual_signal, order)
    
    return lpc_coeffs

def extract_plp_rasta(signal_data, sr, order=13):
    """
    استخراج ویژگی‌های PLP-Rasta
    Extract PLP-Rasta features
    """
    # ابتدا PLP را محاسبه می‌کنیم
    fft = np.fft.rfft(signal_data)
    power_spectrum = np.abs(fft) ** 2
    
    freqs = np.fft.rfftfreq(len(signal_data), 1/sr)
    bark_scale = 6 * np.arcsinh(freqs / 600)
    
    bark_filtered = np.interp(bark_scale, np.linspace(0, bark_scale.max(), len(power_spectrum)), power_spectrum)
    amplitude = np.sqrt(bark_filtered)
    perceptual_amplitude = amplitude ** 0.33
    
    # اعمال فیلتر RASTA (Relative Spectral Transform)
    # فیلتر high-pass برای حذف تغییرات آهسته
    rasta_filter = np.array([-2, -1, 0, 1, 2]) / 10.0
    if len(perceptual_amplitude) > len(rasta_filter):
        perceptual_amplitude = np.convolve(perceptual_amplitude, rasta_filter, mode='same')
    
    perceptual_signal = np.fft.irfft(perceptual_amplitude)
    lpc_coeffs = extract_lpc(perceptual_signal, order)
    
    return lpc_coeffs

def compute_delta(features):
    """
    محاسبه دلتا (مشتق اول)
    Compute delta (first derivative)
    """
    delta = np.zeros_like(features)
    for i in range(1, len(features)):
        delta[i] = features[i] - features[i-1]
    return delta

def compute_delta_delta(features):
    """
    محاسبه دلتا-دلتا (مشتق دوم)
    Compute delta-delta (second derivative)
    """
    delta = compute_delta(features)
    delta_delta = compute_delta(delta)
    return delta_delta

# بارگذاری فایل صوتی
print("Loading audio file...")
audio_path = "audio.wav"
y, sr = librosa.load(audio_path, sr=None)

print(f"Audio loaded: {len(y)} samples, Sample rate: {sr} Hz, Duration: {len(y)/sr:.2f} seconds")

# نمایش سیگنال
fig = plt.figure(figsize=(16, 12))
axes = []
for i in range(6):
    axes.append(plt.subplot(3, 2, i+1))

# نمایش سیگنال در حوزه زمان
axes[0].plot(np.arange(len(y)) / sr, y)
axes[0].set_title('Original Speech Signal (Time Domain)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Time (seconds)')
axes[0].set_ylabel('Amplitude')
axes[0].grid(True)

# نمایش طیف فرکانسی
D = librosa.stft(y)
magnitude = np.abs(D)
axes[1].imshow(magnitude, aspect='auto', origin='lower', cmap='viridis')
axes[1].set_title('Spectrogram', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Time Frame')
axes[1].set_ylabel('Frequency Bin')

# استخراج ویژگی‌های MFCC
print("Extracting MFCC features...")
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
mfcc_mean = np.mean(mfcc, axis=1)

axes[2].plot(mfcc_mean)
axes[2].set_title('MFCC Features (Mean)', fontsize=12, fontweight='bold')
axes[2].set_xlabel('MFCC Coefficient Index')
axes[2].set_ylabel('Value')
axes[2].grid(True)

# محاسبه دلتا و دلتا-دلتا MFCC
print("Computing Delta and Delta-Delta MFCC...")
delta_mfcc = librosa.feature.delta(mfcc)
delta_delta_mfcc = librosa.feature.delta(mfcc, order=2)

delta_mfcc_mean = np.mean(delta_mfcc, axis=1)
delta_delta_mfcc_mean = np.mean(delta_delta_mfcc, axis=1)

axes[3].plot(delta_mfcc_mean, label='Delta MFCC', linewidth=2)
axes[3].plot(delta_delta_mfcc_mean, label='Delta-Delta MFCC', linewidth=2)
axes[3].set_title('Delta and Delta-Delta MFCC Features', fontsize=12, fontweight='bold')
axes[3].set_xlabel('Coefficient Index')
axes[3].set_ylabel('Value')
axes[3].legend()
axes[3].grid(True)

# استخراج ویژگی‌های LPC
print("Extracting LPC features...")
# تقسیم سیگنال به فریم‌ها
frame_length = int(0.025 * sr)  # 25ms
hop_length = int(0.010 * sr)    # 10ms
lpc_coeffs_list = []

for i in range(0, len(y) - frame_length, hop_length):
    frame = y[i:i+frame_length]
    lpc_coeffs = extract_lpc(frame, order=13)
    lpc_coeffs_list.append(lpc_coeffs[1:])  # حذف ضریب اول (همیشه 1)

lpc_mean = np.mean(lpc_coeffs_list, axis=0)
axes[4].plot(lpc_mean)
axes[4].set_title('LPC Features (Mean)', fontsize=12, fontweight='bold')
axes[4].set_xlabel('LPC Coefficient Index')
axes[4].set_ylabel('Value')
axes[4].grid(True)

# استخراج ویژگی‌های PLP و PLP-Rasta
print("Extracting PLP features...")
plp_coeffs_list = []
plp_rasta_coeffs_list = []

for i in range(0, len(y) - frame_length, hop_length):
    frame = y[i:i+frame_length]
    plp_coeffs = extract_plp(frame, sr, order=13)
    plp_rasta_coeffs = extract_plp_rasta(frame, sr, order=13)
    plp_coeffs_list.append(plp_coeffs[1:])
    plp_rasta_coeffs_list.append(plp_rasta_coeffs[1:])

plp_mean = np.mean(plp_coeffs_list, axis=0)
plp_rasta_mean = np.mean(plp_rasta_coeffs_list, axis=0)

axes[5].plot(plp_mean, label='PLP', linewidth=2)
axes[5].plot(plp_rasta_mean, label='PLP-Rasta', linewidth=2)
axes[5].set_title('PLP and PLP-Rasta Features (Mean)', fontsize=12, fontweight='bold')
axes[5].set_xlabel('Coefficient Index')
axes[5].set_ylabel('Value')
axes[5].legend()
axes[5].grid(True)

plt.tight_layout()
plt.savefig('part1_features_extraction.png', dpi=300, bbox_inches='tight')
print("Figure saved as 'part1_features_extraction.png'")
plt.close()

# نمایش مقایسه همه ویژگی‌ها
plt.figure(figsize=(14, 8))

# نرمال‌سازی برای مقایسه
mfcc_norm = (mfcc_mean - mfcc_mean.min()) / (mfcc_mean.max() - mfcc_mean.min() + 1e-10)
lpc_norm = (lpc_mean - lpc_mean.min()) / (lpc_mean.max() - lpc_mean.min() + 1e-10)
plp_norm = (plp_mean - plp_mean.min()) / (plp_mean.max() - plp_mean.min() + 1e-10)
plp_rasta_norm = (plp_rasta_mean - plp_rasta_mean.min()) / (plp_rasta_mean.max() - plp_rasta_mean.min() + 1e-10)

x_mfcc = np.arange(len(mfcc_norm))
x_lpc = np.linspace(0, len(mfcc_norm)-1, len(lpc_norm))
x_plp = np.linspace(0, len(mfcc_norm)-1, len(plp_norm))
x_plp_rasta = np.linspace(0, len(mfcc_norm)-1, len(plp_rasta_norm))

plt.plot(x_mfcc, mfcc_norm, 'o-', label='MFCC', linewidth=2, markersize=6)
plt.plot(x_lpc, lpc_norm, 's-', label='LPC', linewidth=2, markersize=6)
plt.plot(x_plp, plp_norm, '^-', label='PLP', linewidth=2, markersize=6)
plt.plot(x_plp_rasta, plp_rasta_norm, 'd-', label='PLP-Rasta', linewidth=2, markersize=6)

plt.title('Comparison of All Extracted Features (Normalized)', fontsize=14, fontweight='bold')
plt.xlabel('Coefficient Index', fontsize=12)
plt.ylabel('Normalized Value', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('part1_features_comparison.png', dpi=300, bbox_inches='tight')
print("Comparison figure saved as 'part1_features_comparison.png'")
plt.close()

print("\nFeature extraction completed successfully!")
print(f"MFCC shape: {mfcc.shape}")
print(f"LPC coefficients per frame: {len(lpc_mean)}")
print(f"PLP coefficients per frame: {len(plp_mean)}")
print(f"PLP-Rasta coefficients per frame: {len(plp_rasta_mean)}")

