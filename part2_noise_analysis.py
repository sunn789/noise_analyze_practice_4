"""
تمرین 2: افزودن نویز و بررسی تأثیر آن بر ویژگی‌ها
Part 2: Adding Noise and Analyzing Its Impact on Features
"""

import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
import warnings
warnings.filterwarnings('ignore')

# Import functions from part1
from part1_features_extraction import extract_lpc, extract_plp, extract_plp_rasta

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (15, 10)

def add_gaussian_noise(signal_data, snr_db=10):
    """
    افزودن نویز گوسی
    Add Gaussian noise
    """
    signal_power = np.mean(signal_data ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), len(signal_data))
    noisy_signal = signal_data + noise
    return noisy_signal, noise

def add_babble_noise(signal_data, snr_db=10):
    """
    افزودن نویز همهمه (Babble noise)
    Add babble noise (simulated as filtered white noise)
    """
    # شبیه‌سازی نویز همهمه با فیلتر کردن نویز سفید
    white_noise = np.random.normal(0, 1, len(signal_data))
    # فیلتر low-pass برای شبیه‌سازی نویز همهمه
    b, a = signal.butter(4, 0.3, 'low')
    babble_noise = signal.filtfilt(b, a, white_noise)
    
    signal_power = np.mean(signal_data ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    babble_noise = babble_noise * np.sqrt(noise_power / np.mean(babble_noise ** 2))
    
    noisy_signal = signal_data + babble_noise
    return noisy_signal, babble_noise

def add_noisex92_noise(signal_data, snr_db=10):
    """
    افزودن نویز Noisex-92 (شبیه‌سازی شده)
    Add Noisex-92 noise (simulated as colored noise)
    """
    # نویز Noisex-92 معمولاً نویز رنگی است
    # شبیه‌سازی با فیلتر کردن نویز سفید با مشخصات خاص
    white_noise = np.random.normal(0, 1, len(signal_data))
    # فیلتر band-pass برای شبیه‌سازی نویز Noisex-92
    b, a = signal.butter(4, [0.1, 0.4], 'band')
    noisex_noise = signal.filtfilt(b, a, white_noise)
    
    signal_power = np.mean(signal_data ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noisex_noise = noisex_noise * np.sqrt(noise_power / np.mean(noisex_noise ** 2))
    
    noisy_signal = signal_data + noisex_noise
    return noisy_signal, noisex_noise

def spectral_subtraction(noisy_signal, alpha=2.0, beta=0.01):
    """
    فیلتر رفع نویز با روش Spectral Subtraction
    Noise reduction using Spectral Subtraction
    """
    # تبدیل به حوزه فرکانس
    stft = librosa.stft(noisy_signal)
    magnitude = np.abs(stft)
    phase = np.angle(stft)
    
    # تخمین طیف نویز (از ابتدای سیگنال)
    noise_frames = magnitude[:, :int(0.1 * magnitude.shape[1])]
    noise_spectrum = np.mean(noise_frames, axis=1, keepdims=True)
    
    # Spectral Subtraction
    enhanced_magnitude = magnitude - alpha * noise_spectrum
    enhanced_magnitude = np.maximum(enhanced_magnitude, beta * magnitude)
    
    # تبدیل معکوس
    enhanced_stft = enhanced_magnitude * np.exp(1j * phase)
    enhanced_signal = librosa.istft(enhanced_stft)
    
    return enhanced_signal

def wiener_filter(noisy_signal, sr):
    """
    فیلتر رفع نویز وینر
    Wiener filter for noise reduction
    """
    # استفاده از فیلتر وینر ساده
    # تخمین طیف نویز
    stft = librosa.stft(noisy_signal)
    magnitude = np.abs(stft)
    phase = np.angle(stft)
    
    noise_frames = magnitude[:, :int(0.1 * magnitude.shape[1])]
    noise_power = np.mean(noise_frames ** 2, axis=1, keepdims=True)
    signal_power = magnitude ** 2
    
    # فیلتر وینر
    wiener_gain = signal_power / (signal_power + noise_power)
    enhanced_magnitude = magnitude * wiener_gain
    
    enhanced_stft = enhanced_magnitude * np.exp(1j * phase)
    enhanced_signal = librosa.istft(enhanced_stft)
    
    return enhanced_signal

def extract_all_features(signal_data, sr):
    """
    استخراج همه ویژگی‌ها از یک سیگنال
    Extract all features from a signal
    """
    frame_length = int(0.025 * sr)
    hop_length = int(0.010 * sr)
    
    # MFCC
    mfcc = librosa.feature.mfcc(y=signal_data, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfcc, axis=1)
    
    # LPC
    lpc_coeffs_list = []
    for i in range(0, len(signal_data) - frame_length, hop_length):
        frame = signal_data[i:i+frame_length]
        lpc_coeffs = extract_lpc(frame, order=13)
        lpc_coeffs_list.append(lpc_coeffs[1:])
    lpc_mean = np.mean(lpc_coeffs_list, axis=0)
    
    # PLP
    plp_coeffs_list = []
    for i in range(0, len(signal_data) - frame_length, hop_length):
        frame = signal_data[i:i+frame_length]
        plp_coeffs = extract_plp(frame, sr, order=13)
        plp_coeffs_list.append(plp_coeffs[1:])
    plp_mean = np.mean(plp_coeffs_list, axis=0)
    
    # PLP-Rasta
    plp_rasta_coeffs_list = []
    for i in range(0, len(signal_data) - frame_length, hop_length):
        frame = signal_data[i:i+frame_length]
        plp_rasta_coeffs = extract_plp_rasta(frame, sr, order=13)
        plp_rasta_coeffs_list.append(plp_rasta_coeffs[1:])
    plp_rasta_mean = np.mean(plp_rasta_coeffs_list, axis=0)
    
    return {
        'mfcc': mfcc_mean,
        'lpc': lpc_mean,
        'plp': plp_mean,
        'plp_rasta': plp_rasta_mean
    }

def compute_feature_difference(feat1, feat2):
    """
    محاسبه تفاوت بین دو ویژگی
    Compute difference between two features
    """
    # تطبیق طول
    min_len = min(len(feat1), len(feat2))
    feat1 = feat1[:min_len]
    feat2 = feat2[:min_len]
    
    # محاسبه MSE
    mse = np.mean((feat1 - feat2) ** 2)
    
    # محاسبه تغییر نسبی
    relative_change = np.mean(np.abs(feat1 - feat2) / (np.abs(feat1) + 1e-10))
    
    return mse, relative_change

# بارگذاری فایل صوتی
print("Loading audio file...")
audio_path = "audio.wav"
y_clean, sr = librosa.load(audio_path, sr=None)
print(f"Audio loaded: {len(y_clean)} samples, Sample rate: {sr} Hz")

# استخراج ویژگی‌های سیگنال تمیز
print("\nExtracting features from clean signal...")
features_clean = extract_all_features(y_clean, sr)

# افزودن نویزها
snr_db = 10
print(f"\nAdding noise at SNR = {snr_db} dB...")

y_gaussian, noise_gaussian = add_gaussian_noise(y_clean, snr_db)
y_babble, noise_babble = add_babble_noise(y_clean, snr_db)
y_noisex, noise_noisex = add_noisex92_noise(y_clean, snr_db)

# استخراج ویژگی‌های سیگنال‌های نویزی
print("Extracting features from noisy signals...")
features_gaussian = extract_all_features(y_gaussian, sr)
features_babble = extract_all_features(y_babble, sr)
features_noisex = extract_all_features(y_noisex, sr)

# محاسبه تغییرات
print("\nComputing feature changes...")
noise_types = ['Gaussian', 'Babble', 'Noisex-92']
noisy_features = [features_gaussian, features_babble, features_noisex]

feature_names = ['MFCC', 'LPC', 'PLP', 'PLP-Rasta']
feature_keys = ['mfcc', 'lpc', 'plp', 'plp_rasta']

# ذخیره نتایج
results = {name: {noise: {} for noise in noise_types} for name in feature_names}

for i, (name, key) in enumerate(zip(feature_names, feature_keys)):
    for j, (noise_type, noisy_feat) in enumerate(zip(noise_types, noisy_features)):
        mse, rel_change = compute_feature_difference(features_clean[key], noisy_feat[key])
        results[name][noise_type]['mse'] = mse
        results[name][noise_type]['relative_change'] = rel_change

# نمایش نتایج
fig = plt.figure(figsize=(18, 12))

# نمودار 1: نمایش سیگنال‌های نویزی
ax1 = plt.subplot(3, 3, 1)
ax1.plot(np.arange(len(y_clean)) / sr, y_clean, 'b-', linewidth=1, alpha=0.7)
ax1.set_title('Clean Signal', fontsize=11, fontweight='bold')
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Amplitude')
ax1.grid(True, alpha=0.3)

ax2 = plt.subplot(3, 3, 2)
ax2.plot(np.arange(len(y_gaussian)) / sr, y_gaussian, 'r-', linewidth=1, alpha=0.7)
ax2.set_title(f'Gaussian Noise (SNR={snr_db}dB)', fontsize=11, fontweight='bold')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Amplitude')
ax2.grid(True, alpha=0.3)

ax3 = plt.subplot(3, 3, 3)
ax3.plot(np.arange(len(y_babble)) / sr, y_babble, 'g-', linewidth=1, alpha=0.7)
ax3.set_title(f'Babble Noise (SNR={snr_db}dB)', fontsize=11, fontweight='bold')
ax3.set_xlabel('Time (s)')
ax3.set_ylabel('Amplitude')
ax3.grid(True, alpha=0.3)

# نمودار 2: مقایسه ویژگی‌ها - MFCC
ax4 = plt.subplot(3, 3, 4)
ax4.plot(features_clean['mfcc'], 'b-o', label='Clean', linewidth=2, markersize=4)
ax4.plot(features_gaussian['mfcc'], 'r--s', label='Gaussian', linewidth=1.5, markersize=3)
ax4.plot(features_babble['mfcc'], 'g--^', label='Babble', linewidth=1.5, markersize=3)
ax4.plot(features_noisex['mfcc'], 'm--d', label='Noisex-92', linewidth=1.5, markersize=3)
ax4.set_title('MFCC Features Comparison', fontsize=11, fontweight='bold')
ax4.set_xlabel('Coefficient Index')
ax4.set_ylabel('Value')
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3)

# نمودار 3: مقایسه ویژگی‌ها - LPC
ax5 = plt.subplot(3, 3, 5)
x_lpc = np.linspace(0, 12, len(features_clean['lpc']))
ax5.plot(x_lpc, features_clean['lpc'], 'b-o', label='Clean', linewidth=2, markersize=4)
ax5.plot(x_lpc, features_gaussian['lpc'], 'r--s', label='Gaussian', linewidth=1.5, markersize=3)
ax5.plot(x_lpc, features_babble['lpc'], 'g--^', label='Babble', linewidth=1.5, markersize=3)
ax5.plot(x_lpc, features_noisex['lpc'], 'm--d', label='Noisex-92', linewidth=1.5, markersize=3)
ax5.set_title('LPC Features Comparison', fontsize=11, fontweight='bold')
ax5.set_xlabel('Coefficient Index')
ax5.set_ylabel('Value')
ax5.legend(fontsize=8)
ax5.grid(True, alpha=0.3)

# نمودار 4: مقایسه ویژگی‌ها - PLP
ax6 = plt.subplot(3, 3, 6)
x_plp = np.linspace(0, 12, len(features_clean['plp']))
ax6.plot(x_plp, features_clean['plp'], 'b-o', label='Clean', linewidth=2, markersize=4)
ax6.plot(x_plp, features_gaussian['plp'], 'r--s', label='Gaussian', linewidth=1.5, markersize=3)
ax6.plot(x_plp, features_babble['plp'], 'g--^', label='Babble', linewidth=1.5, markersize=3)
ax6.plot(x_plp, features_noisex['plp'], 'm--d', label='Noisex-92', linewidth=1.5, markersize=3)
ax6.set_title('PLP Features Comparison', fontsize=11, fontweight='bold')
ax6.set_xlabel('Coefficient Index')
ax6.set_ylabel('Value')
ax6.legend(fontsize=8)
ax6.grid(True, alpha=0.3)

# نمودار 5: مقایسه ویژگی‌ها - PLP-Rasta
ax7 = plt.subplot(3, 3, 7)
x_rasta = np.linspace(0, 12, len(features_clean['plp_rasta']))
ax7.plot(x_rasta, features_clean['plp_rasta'], 'b-o', label='Clean', linewidth=2, markersize=4)
ax7.plot(x_rasta, features_gaussian['plp_rasta'], 'r--s', label='Gaussian', linewidth=1.5, markersize=3)
ax7.plot(x_rasta, features_babble['plp_rasta'], 'g--^', label='Babble', linewidth=1.5, markersize=3)
ax7.plot(x_rasta, features_noisex['plp_rasta'], 'm--d', label='Noisex-92', linewidth=1.5, markersize=3)
ax7.set_title('PLP-Rasta Features Comparison', fontsize=11, fontweight='bold')
ax7.set_xlabel('Coefficient Index')
ax7.set_ylabel('Value')
ax7.legend(fontsize=8)
ax7.grid(True, alpha=0.3)

# نمودار 6: تغییر نسبی ویژگی‌ها
ax8 = plt.subplot(3, 3, 8)
x_pos = np.arange(len(feature_names))
width = 0.25

gaussian_changes = [results[name]['Gaussian']['relative_change'] for name in feature_names]
babble_changes = [results[name]['Babble']['relative_change'] for name in feature_names]
noisex_changes = [results[name]['Noisex-92']['relative_change'] for name in feature_names]

ax8.bar(x_pos - width, gaussian_changes, width, label='Gaussian', alpha=0.8)
ax8.bar(x_pos, babble_changes, width, label='Babble', alpha=0.8)
ax8.bar(x_pos + width, noisex_changes, width, label='Noisex-92', alpha=0.8)

ax8.set_title('Relative Change in Features', fontsize=11, fontweight='bold')
ax8.set_xlabel('Feature Type')
ax8.set_ylabel('Relative Change')
ax8.set_xticks(x_pos)
ax8.set_xticklabels(feature_names, rotation=45, ha='right')
ax8.legend()
ax8.grid(True, alpha=0.3, axis='y')

# نمودار 7: MSE
ax9 = plt.subplot(3, 3, 9)
gaussian_mse = [results[name]['Gaussian']['mse'] for name in feature_names]
babble_mse = [results[name]['Babble']['mse'] for name in feature_names]
noisex_mse = [results[name]['Noisex-92']['mse'] for name in feature_names]

ax9.bar(x_pos - width, gaussian_mse, width, label='Gaussian', alpha=0.8)
ax9.bar(x_pos, babble_mse, width, label='Babble', alpha=0.8)
ax9.bar(x_pos + width, noisex_mse, width, label='Noisex-92', alpha=0.8)

ax9.set_title('Mean Squared Error (MSE)', fontsize=11, fontweight='bold')
ax9.set_xlabel('Feature Type')
ax9.set_ylabel('MSE')
ax9.set_xticks(x_pos)
ax9.set_xticklabels(feature_names, rotation=45, ha='right')
ax9.legend()
ax9.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('part2_noise_analysis.png', dpi=300, bbox_inches='tight')
print("\nFigure saved as 'part2_noise_analysis.png'")
plt.close()

# اعمال فیلترهای رفع نویز
print("\nApplying noise reduction filters...")

# فیلتر Spectral Subtraction
y_gaussian_ss = spectral_subtraction(y_gaussian)
y_babble_ss = spectral_subtraction(y_babble)
y_noisex_ss = spectral_subtraction(y_noisex)

# فیلتر وینر
y_gaussian_wiener = wiener_filter(y_gaussian, sr)
y_babble_wiener = wiener_filter(y_babble, sr)
y_noisex_wiener = wiener_filter(y_noisex, sr)

# استخراج ویژگی‌ها از سیگنال‌های فیلتر شده
print("Extracting features from filtered signals...")
features_gaussian_ss = extract_all_features(y_gaussian_ss, sr)
features_babble_ss = extract_all_features(y_babble_ss, sr)
features_noisex_ss = extract_all_features(y_noisex_ss, sr)

features_gaussian_wiener = extract_all_features(y_gaussian_wiener, sr)
features_babble_wiener = extract_all_features(y_babble_wiener, sr)
features_noisex_wiener = extract_all_features(y_noisex_wiener, sr)

# محاسبه بهبود
print("Computing improvement after filtering...")
improvements_ss = {}
improvements_wiener = {}

for name, key in zip(feature_names, feature_keys):
    improvements_ss[name] = {}
    improvements_wiener[name] = {}
    
    # برای هر نوع نویز
    for noise_type, noisy_feat, ss_feat, wiener_feat in zip(
        noise_types,
        [features_gaussian, features_babble, features_noisex],
        [features_gaussian_ss, features_babble_ss, features_noisex_ss],
        [features_gaussian_wiener, features_babble_wiener, features_noisex_wiener]
    ):
        # بهبود با Spectral Subtraction
        mse_noisy, _ = compute_feature_difference(features_clean[key], noisy_feat[key])
        mse_ss, _ = compute_feature_difference(features_clean[key], ss_feat[key])
        improvement_ss = (mse_noisy - mse_ss) / mse_noisy * 100
        
        # بهبود با Wiener
        mse_wiener, _ = compute_feature_difference(features_clean[key], wiener_feat[key])
        improvement_wiener = (mse_noisy - mse_wiener) / mse_noisy * 100
        
        improvements_ss[name][noise_type] = improvement_ss
        improvements_wiener[name][noise_type] = improvement_wiener

# نمایش نتایج فیلتر
fig = plt.figure(figsize=(18, 10))

# نمودار 1: مقایسه سیگنال‌ها
ax1 = plt.subplot(2, 3, 1)
# تطبیق طول سیگنال‌ها
min_len = min(len(y_clean), len(y_gaussian_ss), len(y_gaussian_wiener))
time_axis = np.arange(min_len) / sr
ax1.plot(time_axis, y_gaussian[:min_len], 'r-', alpha=0.5, label='Noisy', linewidth=1)
ax1.plot(time_axis, y_gaussian_ss[:min_len], 'b-', alpha=0.7, label='Spectral Subtraction', linewidth=1.5)
ax1.plot(time_axis, y_gaussian_wiener[:min_len], 'g-', alpha=0.7, label='Wiener Filter', linewidth=1.5)
ax1.set_title('Gaussian Noise - Filtered Signals', fontsize=11, fontweight='bold')
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Amplitude')
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)

# نمودار 2: بهبود MFCC
ax2 = plt.subplot(2, 3, 2)
x_pos = np.arange(len(noise_types))
width = 0.35
ss_improvements = [improvements_ss['MFCC'][nt] for nt in noise_types]
wiener_improvements = [improvements_wiener['MFCC'][nt] for nt in noise_types]

ax2.bar(x_pos - width/2, ss_improvements, width, label='Spectral Subtraction', alpha=0.8)
ax2.bar(x_pos + width/2, wiener_improvements, width, label='Wiener Filter', alpha=0.8)
ax2.set_title('MFCC Improvement After Filtering', fontsize=11, fontweight='bold')
ax2.set_xlabel('Noise Type')
ax2.set_ylabel('Improvement (%)')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(noise_types)
ax2.legend()
ax2.grid(True, alpha=0.3, axis='y')

# نمودار 3: بهبود LPC
ax3 = plt.subplot(2, 3, 3)
ss_improvements = [improvements_ss['LPC'][nt] for nt in noise_types]
wiener_improvements = [improvements_wiener['LPC'][nt] for nt in noise_types]

ax3.bar(x_pos - width/2, ss_improvements, width, label='Spectral Subtraction', alpha=0.8)
ax3.bar(x_pos + width/2, wiener_improvements, width, label='Wiener Filter', alpha=0.8)
ax3.set_title('LPC Improvement After Filtering', fontsize=11, fontweight='bold')
ax3.set_xlabel('Noise Type')
ax3.set_ylabel('Improvement (%)')
ax3.set_xticks(x_pos)
ax3.set_xticklabels(noise_types)
ax3.legend()
ax3.grid(True, alpha=0.3, axis='y')

# نمودار 4: بهبود PLP
ax4 = plt.subplot(2, 3, 4)
ss_improvements = [improvements_ss['PLP'][nt] for nt in noise_types]
wiener_improvements = [improvements_wiener['PLP'][nt] for nt in noise_types]

ax4.bar(x_pos - width/2, ss_improvements, width, label='Spectral Subtraction', alpha=0.8)
ax4.bar(x_pos + width/2, wiener_improvements, width, label='Wiener Filter', alpha=0.8)
ax4.set_title('PLP Improvement After Filtering', fontsize=11, fontweight='bold')
ax4.set_xlabel('Noise Type')
ax4.set_ylabel('Improvement (%)')
ax4.set_xticks(x_pos)
ax4.set_xticklabels(noise_types)
ax4.legend()
ax4.grid(True, alpha=0.3, axis='y')

# نمودار 5: بهبود PLP-Rasta
ax5 = plt.subplot(2, 3, 5)
ss_improvements = [improvements_ss['PLP-Rasta'][nt] for nt in noise_types]
wiener_improvements = [improvements_wiener['PLP-Rasta'][nt] for nt in noise_types]

ax5.bar(x_pos - width/2, ss_improvements, width, label='Spectral Subtraction', alpha=0.8)
ax5.bar(x_pos + width/2, wiener_improvements, width, label='Wiener Filter', alpha=0.8)
ax5.set_title('PLP-Rasta Improvement After Filtering', fontsize=11, fontweight='bold')
ax5.set_xlabel('Noise Type')
ax5.set_ylabel('Improvement (%)')
ax5.set_xticks(x_pos)
ax5.set_xticklabels(noise_types)
ax5.legend()
ax5.grid(True, alpha=0.3, axis='y')

# نمودار 6: مقایسه کلی بهبود
ax6 = plt.subplot(2, 3, 6)
x_feat = np.arange(len(feature_names))
width_feat = 0.25

avg_ss_improvements = [np.mean([improvements_ss[name][nt] for nt in noise_types]) for name in feature_names]
avg_wiener_improvements = [np.mean([improvements_wiener[name][nt] for nt in noise_types]) for name in feature_names]

ax6.bar(x_feat - width_feat/2, avg_ss_improvements, width_feat, label='Spectral Subtraction', alpha=0.8)
ax6.bar(x_feat + width_feat/2, avg_wiener_improvements, width_feat, label='Wiener Filter', alpha=0.8)
ax6.set_title('Average Improvement Across All Features', fontsize=11, fontweight='bold')
ax6.set_xlabel('Feature Type')
ax6.set_ylabel('Average Improvement (%)')
ax6.set_xticks(x_feat)
ax6.set_xticklabels(feature_names, rotation=45, ha='right')
ax6.legend()
ax6.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('part2_filtering_results.png', dpi=300, bbox_inches='tight')
print("Filtering results figure saved as 'part2_filtering_results.png'")
plt.close()

# چاپ خلاصه نتایج
print("\n" + "="*60)
print("SUMMARY OF RESULTS")
print("="*60)

print("\nRelative Change in Features (Higher = More Affected by Noise):")
for name in feature_names:
    print(f"\n{name}:")
    for noise_type in noise_types:
        rel_change = results[name][noise_type]['relative_change']
        print(f"  {noise_type}: {rel_change:.4f}")

print("\n" + "-"*60)
print("Improvement After Filtering (%):")
for name in feature_names:
    print(f"\n{name}:")
    for noise_type in noise_types:
        ss_imp = improvements_ss[name][noise_type]
        wiener_imp = improvements_wiener[name][noise_type]
        print(f"  {noise_type}:")
        print(f"    Spectral Subtraction: {ss_imp:.2f}%")
        print(f"    Wiener Filter: {wiener_imp:.2f}%")

print("\n" + "="*60)
print("Analysis completed successfully!")

