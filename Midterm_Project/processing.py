import numpy as np
import librosa
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def process_audio(file_source, save_plot=False, plot_filename="static/plots/plot.png"):
    y, sr = librosa.load(file_source, sr=None)
    # 1. Normalize
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))
    
    # 2. Frame processing (20ms window, 10ms hop)
    frame_length = int(0.02 * sr)
    hop_length = int(0.01 * sr)
    
    # Calculate Short-Time Energy using RMS (Root Mean Square) for clearer amplitude mapping
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length, center=False)[0]
    
    # ZCR
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_length, hop_length=hop_length, center=False)[0]
    
    # Safety truncation to guarantee matching arrays
    min_len = min(len(rms), len(zcr))
    rms = rms[:min_len]
    zcr = zcr[:min_len]
    
    # 3. Voiced Regions Detection
    # Calculate noise threshold from first 200ms
    frames_in_200ms = max(1, int(0.2 * sr / hop_length))
    threshold_energy = np.mean(rms[:frames_in_200ms]) * 2.0
    if threshold_energy < 0.001:
        threshold_energy = 0.05 * np.max(rms)
        
    voiced_indices = np.where((rms > threshold_energy) & (zcr < 0.1))[0]
    
    if len(voiced_indices) == 0:
        return None
    
    # 4. Energy Distribution (RMS amplitude histogram for voiced frames)
    total_voiced_energy = np.sum(rms[voiced_indices])
    energy_dist = []
    if total_voiced_energy > 0:
        hist, bin_edges = np.histogram(rms[voiced_indices], bins=10)
        energy_dist = hist.tolist()
        
    # 5. Calculate Average F0 using Autocorrelation
    min_period = int(sr / 300) # Max 300 Hz
    max_period = int(sr / 60)  # Min 60 Hz
    
    f0s = []
    for idx in voiced_indices:
        start = idx * hop_length
        frame = y[start:start+frame_length]
        if len(frame) < max_period: 
            continue
        r = librosa.autocorrelate(frame)
        if len(r) > max_period:
            peak = np.argmax(r[min_period:max_period]) + min_period
            if peak > 0:
                f0 = sr / peak
                f0s.append(f0)
            
    avg_f0 = np.mean(f0s) if f0s else 0
    std_f0 = np.std(f0s) if f0s else 0
    
    # 6. Classification based on F0 heuristics
    if avg_f0 > 240:
        gender = "child"
    elif avg_f0 > 165:
        gender = "woman"
    elif avg_f0 > 80:
        gender = "male"
    else:
        gender = "unknown"
        
    # 7. FFT and first dominant harmonic
    yf = np.fft.rfft(y)
    xf = np.fft.rfftfreq(len(y), 1/sr)
    
    valid_idx = np.where((xf >= 60) & (xf <= 350))[0]
    if len(valid_idx) > 0:
        max_idx = valid_idx[np.argmax(np.abs(yf[valid_idx]))]
        fft_dominant_harmonic = xf[max_idx]
    else:
        fft_dominant_harmonic = 0
        
    # 8. Plotting vs FFT Compare
    if save_plot and len(voiced_indices) > 0:
        rep_idx = voiced_indices[len(voiced_indices)//2]
        start = rep_idx * hop_length
        frame = y[start:start+frame_length]
        
        # Apply hamming window to the frame for better FFT
        frame = frame * np.hamming(len(frame))
        
        plt.style.use('dark_background')
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Autocorrelation subplot
        r = librosa.autocorrelate(frame)
        ax1.plot(r, color='#3b82f6')
        ax1.set_title("Autocorrelation (Vocied Frame)")
        ax1.set_xlabel("Lag (samples)")
        ax1.set_ylabel("Magnitude")
        ax1.grid(alpha=0.3)
        
        # FFT subplot
        f_frame = np.abs(np.fft.rfft(frame))
        xf_frame = np.fft.rfftfreq(len(frame), 1/sr)
        ax2.plot(xf_frame, f_frame, color='#ef4444')
        ax2.set_xlim(0, 1000)
        ax2.set_title("FFT Spectrum (Voiced Frame)")
        ax2.set_xlabel("Frequency (Hz)")
        ax2.set_ylabel("Magnitude")
        ax2.grid(alpha=0.3)
        
        # Adding some dark mode/premium styling directly to the plt if we want, but default works
        # transparent bg could be nice
        plt.tight_layout()
        plt.savefig(plot_filename, bbox_inches='tight', transparent=True)
        plt.close(fig)
        
    return {
        "pred_gender": gender,
        "avg_f0": float(avg_f0),
        "std_f0": float(std_f0),
        "avg_zcr": float(np.mean(zcr) * sr), # Scaled to Zero-Passes Per Second
        "fft_harmonic": float(fft_dominant_harmonic),
        "rms_energy_distribution": energy_dist
    }
