import joblib
import pandas as pd

from src.data_loader import load_data
from src.feature_engineering import create_features
from src.train_model import train_final_model
from src.evaluate import evaluate_model

# Chargement
X, y, X_test, test_ids = load_data()

# Feature engineering
X_fe = create_features(X)
X_test_fe = create_features(X_test)

# Train + évaluation
model = train_final_model(X_fe, y)

evaluate_model(model, X_fe, y)

# Sauvegarde best model
joblib.dump(model, "models/best_model.pkl")

# Prédictions test
preds_test = model.predict(X_test_fe)

submission = pd.DataFrame(preds_test, columns=y.columns)
submission.insert(0, "ID", test_ids.values)

submission.to_csv("submission_rf_enriched.csv", index=False)

print("Submission générée.")