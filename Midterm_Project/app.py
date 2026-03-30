from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import os
import uuid
import json
import traceback
from processing import process_audio

app = Flask(__name__)
CORS(app)

app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['PLOT_FOLDER'] = 'static/plots'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['PLOT_FOLDER'], exist_ok=True)

CACHE_FILE = "metrics_cache.json"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'audio' not in request.files:
        return jsonify({"error": "No audio file provided"}), 400
        
    file = request.files['audio']
    if file.filename == '':
        return jsonify({"error": "Empty filename"}), 400
        
    filename = str(uuid.uuid4()) + ".wav"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    plot_filename = f"plot_{uuid.uuid4()}.png"
    plot_path = os.path.join(app.config['PLOT_FOLDER'], plot_filename)
    
    try:
        result = process_audio(filepath, save_plot=True, plot_filename=plot_path)
        if result is None:
            return jsonify({"error": "Could not identify voiced regions in audio."}), 400
            
        result["plot_url"] = f"/static/plots/{plot_filename}"
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/run-analysis', methods=['POST'])
def run_analysis():
    # 1. Check Cache explicitly
    force_refresh = request.args.get('force', 'false').lower() == 'true'
    if not force_refresh and os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r') as f:
                cached_data = json.load(f)
                return jsonify(cached_data)
        except Exception as e:
            print("Warning: Failed to read cache:", e)

    # 2. Reset and build the fresh structural payload
    fresh_metrics = {
        "status": "calculating",
        "total_files": 0,
        "accuracy": 0.0,
        "confusion_matrix": {
            "male": {"male": 0, "woman": 0, "child": 0, "unknown": 0},
            "woman": {"male": 0, "woman": 0, "child": 0, "unknown": 0},
            "child": {"male": 0, "woman": 0, "child": 0, "unknown": 0}
        },
        "std_f0_by_class": {"male": 0.0, "woman": 0.0, "child": 0.0},
        "avg_f0_by_class": {"male": 0.0, "woman": 0.0, "child": 0.0},
        "avg_zcr_by_class": {"male": 0.0, "woman": 0.0, "child": 0.0},
        "total_samples_by_class": {"male": 0, "woman": 0, "child": 0},
        "success_by_class": {"male": 0.0, "woman": 0.0, "child": 0.0}
    }

    metadata_path = "Dataset/master_metadata.xlsx"
    if not os.path.exists(metadata_path):
        return jsonify({"error": "Dataset/master_metadata.xlsx not found."}), 404
        
    try:
        df = pd.read_excel(metadata_path)
    except Exception as e:
        return jsonify({"error": f"Error reading metadata: {e}"}), 500
        
    total_files = len(df)
    correct = 0
    total_processed = 0
    f0s_by_class = {"male": [], "woman": [], "child": []}
    zcrs_by_class = {"male": [], "woman": [], "child": []}
    
    for idx, row in df.iterrows():
        try:
            filepath = str(row["file_path"]).replace('\\', '/')
            true_gender = str(row["gender"]).lower().strip()
            if true_gender == "female":
                true_gender = "woman"
            
            if true_gender not in ["male", "woman", "child"]:
                continue
                
            if os.path.exists(filepath):
                result = process_audio(filepath, save_plot=False)
                if result:
                    pred = result["pred_gender"]
                    
                    if pred in fresh_metrics["confusion_matrix"][true_gender]:
                        fresh_metrics["confusion_matrix"][true_gender][pred] += 1
                    else:
                        fresh_metrics["confusion_matrix"][true_gender]["unknown"] += 1
                                
                    if pred == true_gender:
                        correct += 1
                            
                    if pred in f0s_by_class:
                        f0s_by_class[pred].append(result["avg_f0"])
                        zcrs_by_class[pred].append(result["avg_zcr"])
                            
                    total_processed += 1
        except Exception as e:
            pass # Silently skip strictly corrupted rows
            
    if total_processed > 0:
        fresh_metrics["accuracy"] = float((correct / total_processed) * 100)
        for g in ["male", "woman", "child"]:
            if len(f0s_by_class[g]) > 0:
                fresh_metrics["std_f0_by_class"][g] = float(np.std(f0s_by_class[g]))
                fresh_metrics["avg_f0_by_class"][g] = float(np.mean(f0s_by_class[g]))
                fresh_metrics["avg_zcr_by_class"][g] = float(np.mean(zcrs_by_class[g]))
                
            total_for_g = float(sum(fresh_metrics["confusion_matrix"][g].values()))
            fresh_metrics["total_samples_by_class"][g] = total_for_g
            if total_for_g > 0:
                fresh_metrics["success_by_class"][g] = float((fresh_metrics["confusion_matrix"][g][g] / total_for_g) * 100)
                
    fresh_metrics["total_files"] = total_processed
    fresh_metrics["status"] = "ready"
    
    # 3. Cache the newly computed metrics payload for instant consecutive subsequent access
    try:
        with open(CACHE_FILE, 'w') as f:
            json.dump(fresh_metrics, f)
    except Exception as e:
        print("Warning: Could not save metrics cache:", e)
        
    return jsonify(fresh_metrics)

if __name__ == '__main__':
    app.run(debug=True, port=5003)
