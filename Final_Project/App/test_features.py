import joblib
import warnings
warnings.filterwarnings('ignore')

scaler = joblib.load('used_scaler.pkl')
print(list(scaler.feature_names_in_))
