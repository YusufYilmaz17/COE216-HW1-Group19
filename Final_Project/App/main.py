import os
import tempfile
import joblib
import numpy as np
import librosa
from scipy.stats import skew, kurtosis
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import warnings

warnings.filterwarnings('ignore')

# --- Configuration & Paths ---
BASE_APP_DIR = "/home/brico/Downloads/University/2.Sınıf 2.Dönem/COE216 - Signals and Systems/Homeworks/Final_Project/Phase_1/App"
SCALER_PATH = os.path.join(BASE_APP_DIR, "used_scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(BASE_APP_DIR, "used_label_encoder.pkl")
FEATURE_SELECTOR_PATH = os.path.join(BASE_APP_DIR, "used_feature_selector.pkl")
MODEL_PATH = os.path.join(BASE_APP_DIR, "used_emotion_model.pkl")

# Globals to hold our loaded artifacts
loaded_scaler = None
loaded_label_encoder = None
loaded_feature_selector = None
loaded_model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global loaded_scaler, loaded_label_encoder, loaded_feature_selector, loaded_model
    
    print("Loading production artifacts...")
    try:
        loaded_scaler = joblib.load(SCALER_PATH)
        loaded_label_encoder = joblib.load(LABEL_ENCODER_PATH)
        loaded_feature_selector = joblib.load(FEATURE_SELECTOR_PATH)
        loaded_model = joblib.load(MODEL_PATH)
        print("All artifacts successfully loaded.")
    except Exception as e:
        print(f"Failed to load artifacts: {e}")
        
    yield
    print("Shutting down and cleaning up...")
    
app = FastAPI(title="Speech Emotion Recognition Demo", lifespan=lifespan)

templates_dir = os.path.join(BASE_APP_DIR, "templates")
templates = Jinja2Templates(directory=templates_dir)

def calculate_statistics(feature_array, feature_name):
    if feature_array is None or feature_array.size == 0:
        return {
            f'{feature_name}_mean': np.nan,
            f'{feature_name}_std': np.nan,
            f'{feature_name}_min': np.nan,
            f'{feature_name}_max': np.nan,
            f'{feature_name}_skew': np.nan,
            f'{feature_name}_kurtosis': np.nan
        }
    flat_array = feature_array.flatten()
    return {
        f'{feature_name}_mean': float(np.mean(flat_array)),
        f'{feature_name}_std': float(np.std(flat_array)),
        f'{feature_name}_min': float(np.min(flat_array)),
        f'{feature_name}_max': float(np.max(flat_array)),
        f'{feature_name}_skew': float(skew(flat_array, nan_policy='omit')),
        f'{feature_name}_kurtosis': float(kurtosis(flat_array, nan_policy='omit'))
    }

def extract_audio_features(file_path):
    y, sr = librosa.load(file_path, sr=None)
    y, _ = librosa.effects.trim(y, top_db=30)
    features = {}

    def add_feature_and_deltas(feat_array, name):
        if feat_array.ndim == 1:
            feat_array = feat_array.reshape(1, -1)
        for i in range(feat_array.shape[0]):
            feat_name = f'{name}_{i+1}' if feat_array.shape[0] > 1 else name
            features.update(calculate_statistics(feat_array[i, :], feat_name))
        if feat_array.shape[1] >= 3:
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

    zcr = librosa.feature.zero_crossing_rate(y)
    features.update(calculate_statistics(zcr, 'zcr'))
    
    rms = librosa.feature.rms(y=y)
    add_feature_and_deltas(rms, 'rms')
    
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
        
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    add_feature_and_deltas(mfccs, 'mfcc')
        
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    add_feature_and_deltas(spectral_centroid, 'spectral_centroid')
    
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    add_feature_and_deltas(spectral_rolloff, 'spectral_rolloff')
    
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    add_feature_and_deltas(spectral_contrast, 'spectral_contrast')
        
    chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
    add_feature_and_deltas(chroma_stft, 'chroma')
    
    mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr)
    mel_mean = np.mean(mel_spectrogram, axis=1) 
    features.update(calculate_statistics(mel_mean, 'mel_spectrogram_mean'))
    
    chroma_cqt = librosa.feature.chroma_cqt(y=y, sr=sr)
    add_feature_and_deltas(chroma_cqt, 'chroma_cqt')
        
    spectral_flatness = librosa.feature.spectral_flatness(y=y)
    add_feature_and_deltas(spectral_flatness, 'spectral_flatness')
    
    y_harmonic, _ = librosa.effects.hpss(y)
    tonnetz = librosa.feature.tonnetz(y=y_harmonic, sr=sr)
    add_feature_and_deltas(tonnetz, 'tonnetz')
        
    return features


def extract_comprehensive_features(audio_bytes: bytes, gender: str) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        tmp_file.write(audio_bytes)
        tmp_file_path = tmp_file.name
        
    try:
        # 1. Extract audio features dict
        feature_dict = extract_audio_features(tmp_file_path)
        
        # 2. Assign default age
        feature_dict['age'] = 20.0
        
        # 3. Categorical encoding for gender
        # Scaler expects 'gender_female' and 'gender_male'.
        # If 'child', both are 0 since 'child' was dropped in drop_first.
        g = gender.lower()
        feature_dict['gender_female'] = 1.0 if g == 'female' else 0.0
        feature_dict['gender_male'] = 1.0 if g == 'male' else 0.0
        
        # 4. Construct final array aligned with scaler features
        final_features = []
        for col in loaded_scaler.feature_names_in_:
            val = feature_dict.get(col, 0.0)
            if np.isnan(val):
                val = 0.0
            final_features.append(val)
            
        return np.array(final_features)
        
    finally:
        if os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
async def predict_emotion(
    file: UploadFile = File(...),
    gender: str = Form("Male")
):
    if not file.filename.endswith((".wav", ".mp3", ".ogg")):
        return JSONResponse(status_code=400, content={"error": "Unsupported file format. Please upload an audio file."})
        
    if not all([loaded_scaler, loaded_label_encoder, loaded_feature_selector, loaded_model]):
        return JSONResponse(status_code=500, content={"error": "Machine learning artifacts are not fully loaded."})

    try:
        audio_bytes = await file.read()
        feature_vector = extract_comprehensive_features(audio_bytes, gender)
        feature_matrix = feature_vector.reshape(1, -1)
        
        # Pipeline execution:
        import pandas as pd
        # Pass DataFrame to scaler to avoid the "fitted with feature names" warning
        df_features = pd.DataFrame(feature_matrix, columns=loaded_scaler.feature_names_in_)
        
        scaled_features = loaded_scaler.transform(df_features)
        selected_features = loaded_feature_selector.transform(scaled_features)
        predicted_idx = loaded_model.predict(selected_features)
        predicted_emotion = loaded_label_encoder.inverse_transform(predicted_idx)
        
        return {"emotion": str(predicted_emotion[0])}
        
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
