# Speech Processing - Exercise 4: Feature Robustness Analysis

## Overview

This project analyzes the robustness of different speech features (MFCC, LPC, PLP, and PLP-Rasta) against various types of noise. The analysis includes feature extraction from clean speech signals, noise addition, and noise reduction filtering.

**Note:** The Persian audio file used in this project was downloaded from the [Persian-Farsi Speech dataset on HuggingFace](https://huggingface.co/datasets/Thomcles/Persian-Farsi-Speech/viewer/default/train).

## Project Structure

```
.
├── audio.wav                          # Input audio file (Persian speech)
├── part1_features_extraction.py       # Part 1: Feature extraction
├── part2_noise_analysis.py            # Part 2: Noise analysis and filtering
├── part1_features_extraction.png      # Results from part 1
├── part1_features_comparison.png       # Feature comparison
├── part2_noise_analysis.png           # Noise impact analysis
├── part2_filtering_results.png        # Filtering results
└── README.md                          # This file
```

## Part 1: Feature Extraction

### Objectives
1. Load and display the speech signal
2. Extract MFCC, LPC, PLP, and PLP-Rasta features
3. Compute delta and delta-delta MFCC features

### Implementation

The script `part1_features_extraction.py` performs the following:

1. **Audio Loading**: Loads the audio file using librosa
2. **Signal Visualization**: Displays the time-domain signal and spectrogram
3. **MFCC Extraction**: Computes 13 MFCC coefficients using librosa
4. **Delta Features**: Computes first and second derivatives of MFCC
5. **LPC Extraction**: Implements Linear Predictive Coding with 13 coefficients
6. **PLP Extraction**: Implements Perceptual Linear Prediction
7. **PLP-Rasta Extraction**: Implements PLP with RASTA filtering

### Results

![Feature Extraction](part1_features_extraction.png)

The figure shows:
- Original speech signal in time domain
- Spectrogram of the signal
- MFCC features (mean across frames)
- Delta and Delta-Delta MFCC features
- LPC features
- PLP and PLP-Rasta features

![Feature Comparison](part1_features_comparison.png)

This figure compares all extracted features (normalized) to show their relative characteristics.

## Part 2: Noise Analysis and Filtering

### Objectives
1. Add different types of noise (Gaussian, Babble, Noisex-92)
2. Recompute features for noisy signals
3. Analyze the impact of noise on each feature type
4. Apply noise reduction filters (Spectral Subtraction and Wiener Filter)
5. Evaluate the improvement after filtering

### Implementation

The script `part2_noise_analysis.py` performs the following:

1. **Noise Addition**:
   - **Gaussian Noise**: White Gaussian noise at specified SNR
   - **Babble Noise**: Simulated as filtered white noise (low-pass)
   - **Noisex-92 Noise**: Simulated as colored noise (band-pass)

2. **Feature Comparison**: Computes MSE and relative change for each feature type

3. **Noise Reduction**:
   - **Spectral Subtraction**: Removes estimated noise spectrum
   - **Wiener Filter**: Optimal filtering based on signal and noise power

### Results

![Noise Analysis](part2_noise_analysis.png)

The figure shows:
- Clean and noisy signals
- Feature comparisons for each noise type
- Relative change and MSE metrics

### Key Findings

#### Relative Change in Features (Higher = More Affected by Noise)

The analysis shows that different features are affected differently by various noise types:

- **MFCC**: Generally robust, but shows sensitivity to all noise types
- **LPC**: More sensitive to noise, especially Gaussian noise
- **PLP**: Shows moderate sensitivity
- **PLP-Rasta**: Designed to be more robust, showing better resistance to noise

#### Improvement After Filtering

![Filtering Results](part2_filtering_results.png)

The filtering results show:

1. **Spectral Subtraction**:
   - Most effective for LPC and PLP features
   - Shows significant improvement (70-97%) for LPC and PLP
   - Less effective for MFCC and PLP-Rasta in some cases

2. **Wiener Filter**:
   - More consistent improvement across all features
   - Best performance for MFCC (40-60% improvement)
   - Good performance for LPC and PLP (20-30% improvement)
   - Some negative results for PLP-Rasta (may indicate over-filtering)

### Observations

1. **Feature Robustness**:
   - PLP-Rasta shows the best inherent robustness to noise
   - MFCC is generally robust but benefits from filtering
   - LPC is most sensitive but shows greatest improvement with filtering

2. **Noise Type Impact**:
   - Gaussian noise affects all features similarly
   - Babble noise has varying impact depending on feature type
   - Noisex-92 shows moderate impact

3. **Filtering Effectiveness**:
   - Spectral Subtraction works best for LPC and PLP
   - Wiener Filter provides more balanced improvement
   - Some features may be over-filtered, leading to degradation

## Technical Details

### Dependencies

```python
- numpy
- librosa
- matplotlib
- scipy
```

### Feature Extraction Parameters

- **Frame Length**: 25 ms
- **Hop Length**: 10 ms
- **LPC Order**: 13
- **MFCC Coefficients**: 13
- **SNR for Noise**: 10 dB

### Algorithms

1. **LPC**: Levinson-Durbin recursion for autocorrelation-based LPC
2. **PLP**: Bark scale transformation + perceptual compression + LPC
3. **PLP-Rasta**: PLP with RASTA (Relative Spectral Transform) filtering
4. **Spectral Subtraction**: Power spectrum subtraction with over-subtraction factor
5. **Wiener Filter**: Optimal filter based on signal-to-noise ratio

## Usage

### Running Part 1

```bash
python3 part1_features_extraction.py
```

This will generate:
- `part1_features_extraction.png`
- `part1_features_comparison.png`

### Running Part 2

```bash
python3 part2_noise_analysis.py
```

This will generate:
- `part2_noise_analysis.png`
- `part2_filtering_results.png`

## Conclusions

1. **PLP-Rasta** demonstrates the best inherent robustness to noise among the tested features
2. **LPC** shows the greatest improvement after filtering, making it suitable for noisy environments with proper preprocessing
3. **MFCC** provides a good balance between robustness and filtering improvement
4. **Wiener Filter** generally provides more consistent results than Spectral Subtraction
5. The choice of feature and filtering method should depend on the specific application and noise characteristics

## References

- Audio dataset: [Persian-Farsi Speech on HuggingFace](https://huggingface.co/datasets/Thomcles/Persian-Farsi-Speech/viewer/default/train)
- MFCC: Mel-Frequency Cepstral Coefficients
- LPC: Linear Predictive Coding
- PLP: Perceptual Linear Prediction
- RASTA: Relative Spectral Transform

---

**Note**: For the Persian version of this report, please see `README_FA.md`.

