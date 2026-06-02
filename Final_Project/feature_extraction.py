import pandas as pd
import librosa
import numpy as np
from scipy.stats import skew, kurtosis
import warnings
import os

# Ignore warnings from librosa
warnings.filterwarnings('ignore')

def calculate_statistics(feature_array, feature_name):
    """
    Calculates mean, standard deviation, min, max, skewness, and kurtosis for a given feature array.
    Provides a global 'signature' for the entire clip.
    """
    if feature_array is None or feature_array.size == 0:
        return {
            f'{feature_name}_mean': np.nan,
            f'{feature_name}_std': np.nan,
            f'{feature_name}_min': np.nan,
            f'{feature_name}_max': np.nan,
            f'{feature_name}_skew': np.nan,
            f'{feature_name}_kurtosis': np.nan
        }
    
    # Flatten array in case of multi-dimensional features (like Mel Spectrogram mean across time)
    flat_array = feature_array.flatten()
    
    return {
        f'{feature_name}_mean': np.mean(flat_array),
        f'{feature_name}_std': np.std(flat_array),
        f'{feature_name}_min': np.min(flat_array),
        f'{feature_name}_max': np.max(flat_array),
        f'{feature_name}_skew': float(skew(flat_array, nan_policy='omit')),
        f'{feature_name}_kurtosis': float(kurtosis(flat_array, nan_policy='omit'))
    }

def extract_features(file_path):
    """
    Extracts standard, spectral, advanced temporal, and mel-spectrogram features from an audio file.
    """
    try:
        # Load audio file
        y, sr = librosa.load(file_path, sr=None)
        
        # Robust silence removal before feature extraction
        y, _ = librosa.effects.trim(y, top_db=30)
        
        features = {}
        
        def add_feature_and_deltas(feat_array, name):
            """Helper to add base features, deltas, and delta-deltas."""
            if feat_array.ndim == 1:
                feat_array = feat_array.reshape(1, -1)
                
            # Base features
            for i in range(feat_array.shape[0]):
                feat_name = f'{name}_{i+1}' if feat_array.shape[0] > 1 else name
                features.update(calculate_statistics(feat_array[i, :], feat_name))
                
            # Deltas
            if feat_array.shape[1] >= 3: # Delta requires at least length 3
                try:
                    delta_feat = librosa.feature.delta(feat_array)
                    for i in range(delta_feat.shape[0]):
                        feat_name = f'delta_{name}_{i+1}' if delta_feat.shape[0] > 1 else f'delta_{name}'
                        features.update(calculate_statistics(delta_feat[i, :], feat_name))
                        
                    delta2_feat = librosa.feature.delta(feat_array, order=2)
                    for i in range(delta2_feat.shape[0]):
                        feat_name = f'delta2_{name}_{i+1}' if delta2_feat.shape[0] > 1 else f'delta2_{name}'
                        features.update(calculate_statistics(delta2_feat[i, :], feat_name))
                except Exception:
                    pass
        
        # --- 1. Standard Features ---
        # ZCR
        zcr = librosa.feature.zero_crossing_rate(y)
        features.update(calculate_statistics(zcr, 'zcr'))
        
        # RMS Energy (Envelopes)
        rms = librosa.feature.rms(y=y)
        add_feature_and_deltas(rms, 'rms')
        
        # Pitch (F0)
        pitches, magnitudes = librosa.core.piptrack(y=y, sr=sr)
        pitch_vals = []
        for i in range(magnitudes.shape[1]):
            index = magnitudes[:, i].argmax()
            pitch = pitches[index, i]
            if pitch > 0:
                pitch_vals.append(pitch)
        pitch_vals = np.array(pitch_vals)
        if len(pitch_vals) > 0:
            features.update(calculate_statistics(pitch_vals, 'pitch'))
        else:
            features.update(calculate_statistics(np.array([0.0]), 'pitch'))
            
        # --- 2. Spectral Features ---
        # MFCCs (20 coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        add_feature_and_deltas(mfccs, 'mfcc')
            
        # Spectral Centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        add_feature_and_deltas(spectral_centroid, 'spectral_centroid')
        
        # Spectral Rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        add_feature_and_deltas(spectral_rolloff, 'spectral_rolloff')
        
        # Spectral Contrast
        spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        add_feature_and_deltas(spectral_contrast, 'spectral_contrast')
            
        # Chroma STFT
        chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
        add_feature_and_deltas(chroma_stft, 'chroma')
        
        # --- 3. Mel-Spectrogram ---
        mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr)
        mel_mean = np.mean(mel_spectrogram, axis=1) 
        features.update(calculate_statistics(mel_mean, 'mel_spectrogram_mean'))
        
        # --- 4. Advanced Spectral & Harmonic Features ---
        # Chroma CQT
        chroma_cqt = librosa.feature.chroma_cqt(y=y, sr=sr)
        add_feature_and_deltas(chroma_cqt, 'chroma_cqt')
            
        # Spectral Flatness
        spectral_flatness = librosa.feature.spectral_flatness(y=y)
        add_feature_and_deltas(spectral_flatness, 'spectral_flatness')
        
        # Tonnetz (requires harmonic component)
        y_harmonic, _ = librosa.effects.hpss(y)
        tonnetz = librosa.feature.tonnetz(y=y_harmonic, sr=sr)
        add_feature_and_deltas(tonnetz, 'tonnetz')
            
        return features
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def main():
    metadata_file = 'master_metadata.xlsx'
    output_file = 'comprehensive_emotion_dataset.csv'
    
    print(f"Loading metadata from '{metadata_file}'...")
    try:
        df = pd.read_excel(metadata_file)
    except FileNotFoundError:
        print(f"Error: Could not find '{metadata_file}'. Please ensure it exists in the directory.")
        return
    except Exception as e:
        print(f"Error loading metadata: {e}")
        return

    # Data Integrity: Standardize feeling labels
    if 'feeling' in df.columns:
        print("Standardizing 'feeling' labels...")
        df['feeling'] = df['feeling'].replace({'Furious': 'Angry', 'Shocked': 'Surprised'})
    else:
        print("Warning: 'feeling' column not found in metadata.")
        
    extracted_features_list = []
    successful = 0
    failed = 0
    
    total_files = len(df)
    print(f"Starting feature extraction for {total_files} files...")
    
    # Iterate through file_path
    for index, row in df.iterrows():
        if 'file_path' not in row:
            print("Error: 'file_path' column missing in metadata. Skipping row.")
            failed += 1
            continue
            
        file_path = str(row['file_path'])
        features = extract_features(file_path)
        
        if features is not None:
            # Concatenate all extracted features directly with original columns
            combined_data = row.to_dict()
            combined_data.update(features)
            extracted_features_list.append(combined_data)
            successful += 1
        else:
            failed += 1
            
        # Progress Log
        if (index + 1) % 10 == 0 or (index + 1) == total_files:
            print(f"Processed {index + 1}/{total_files} files...")
            
    # Summary Logging
    print("\n--- Extraction Summary ---")
    print(f"Successfully processed {successful} files.")
    print(f"Failed to process {failed} files.")
    
    # Output to CSV
    if extracted_features_list:
        print(f"Saving dataset to '{output_file}'...")
        final_df = pd.DataFrame(extracted_features_list)
        final_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print("Done!")
    else:
        print("No features were extracted. Dataset not saved.")

if __name__ == '__main__':
    main()
