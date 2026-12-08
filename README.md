# Hybrid XAI for Intrusion Detection

Random Forest + TreeSHAP + LIME + TreeSHAP-guided redundancy-aware SP-LIME,
with a web UI that predicts a session and explains why.

```
xai-ids/
├── setup_in_colab.ipynb   Run this in Colab: train, deploy backend, push to GitHub
├── backend/               FastAPI service + train.py  (hosted on Hugging Face Spaces)
└── frontend/              Static UI                   (hosted on Vercel)
```

## From a tablet (no PC)
1. Extract nothing. Upload `setup_in_colab.ipynb` to colab.research.google.com (File → Upload notebook).
2. Create an empty GitHub repo (github.com → New). Make tokens: GitHub (classic, `repo` scope) and Hugging Face (write).
3. Run the notebook cells in order. When asked, upload `xai-ids.zip` and your dataset together.
4. In Vercel: Add New → Project → pick the repo → Root Directory `frontend` → Deploy.

## On a PC (optional)
```bash
cd backend && pip install -r requirements.txt
python train.py --data /path/to/cybersecurity_intrusion_data.xlsx
uvicorn main:app --reload --port 8000
cd ../frontend && python -m http.server 5500
```
