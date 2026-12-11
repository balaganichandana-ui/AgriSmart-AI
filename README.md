# AgriSmart AI — Phase 1

A Flask + scikit-learn crop recommendation prototype based on N, P, K, temperature, humidity, soil pH and rainfall.

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py
python app.py
```

Open http://127.0.0.1:5000

## What Phase 1 changes

- Removes the inconsistent double-scaling from the old Flask prediction route. Random Forest does not require scaling.
- Retrains a 300-tree Random Forest with a stratified 80/20 train/test split.
- Saves one fitted scikit-learn Pipeline using joblib.
- Writes evaluation metrics and a confusion matrix.
- Adds input validation and top-three class recommendations.
- Adds a responsive Bootstrap interface.

## Important limitations

The supplied dataset has 2,200 rows and 22 crop labels. The displayed model scores are class probabilities, not calibrated probabilities of crop success or yield. This prototype is educational and is not a substitute for local agronomic advice. Evaluate with region-specific data before real-world use.
