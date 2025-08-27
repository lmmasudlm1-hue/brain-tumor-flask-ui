
# Brain Tumor Detector (Flask UI, .pkl model)

A minimal, modern Flask web app to upload an MRI image and predict **Tumor / No Tumor** with probability using your **.pkl** model.

## 🚀 Quickstart
1. Place your model file at the project root as `brain_tumor_model.pkl` (or set `MODEL_PATH` env var).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the server:
   ```bash
   python app.py
   ```
   Open http://127.0.0.1:5000/

## 🔧 Environment Options
- `IMAGE_SIZE` (default `224`): resize dimension (224→224).
- `NORMALIZE` (`1` or `0`): whether to divide pixels by 255.
- `USE_GRAYSCALE` (`1` or `0`): convert to grayscale before resize.
- `MODEL_PATH`: custom path to your `.pkl` model.

## 🧠 Model Notes
- Works best if your `.pkl` is a scikit-learn style classifier.
- The app tries, in order: `predict_proba` → `decision_function` → `predict`.
- Input vector is the flattened image after preprocessing. If your model expects a
  different shape or additional transforms, update `preprocess_image()` accordingly.

## 🛣 API (Optional)
`POST /api/predict` with form-data field `image` (file upload). Returns JSON:
```json
{ "label": "tumor|no_tumor", "probability": 0.87 }
```

## 📁 Project Structure
```text
brain-tumor-flask-ui/
├─ app.py
├─ requirements.txt
├─ README.md
├─ templates/
│  └─ index.html
└─ static/
   ├─ css/style.css
   └─ uploads/        # saved user images
```

## 🔐 Security Tips
- Never expose this app publicly without adding auth and rate limiting.
- Validate inputs; consider scanning uploads for malicious content.
- Serve behind a production server (e.g., `gunicorn`) and a reverse proxy.

## 🐳 Production (Optional)
Example Gunicorn command:
```bash
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```
