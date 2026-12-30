# 📰 NewsLens AI — News Topic Classifier (AG News)

Web app for the DHC internship NLP project: paste a headline or short article and get its
topic (**World, Sports, Business, Sci/Tech**), the probability of each topic, and **the words
that decided it**. Clean React UI with a **GitHub** button in the header, on the home page
and on the About page.

- **Frontend:** React + Vite → **Vercel**
- **Backend:** FastAPI + scikit-learn → **Render** (free plan friendly, ~190 MB RAM)
- **Model:** trained and included. **It works as soon as it's deployed.**
- **Optional BERT:** `ml/bert_train_and_export.ipynb` (Colab, GPU) adds a fine-tuned BERT-mini
  served with ONNX Runtime (no PyTorch on the server).

```
newslens-ai/
├── backend/
│   ├── app/main.py          /health, /api/classify, /api/classify-batch, /api/model-info
│   ├── app/classifier.py    TF-IDF model + word explanations; optional BERT (ONNX) with a built-in WordPiece tokenizer
│   ├── app/train.py         python -m app.train  (≈3 min)
│   └── models/              tfidf_logreg.joblib + model_info.json (included)
├── frontend/                Classify (single or up to 50 at once), Model and About pages
├── ml/
│   ├── bert_train_and_export.ipynb   optional BERT fine-tuning + ONNX export
│   └── original/                     first notebook and README
└── render.yaml
```

## Results (official AG News test set, 7,600 articles)

| Model | Full article | Headline only | Weighted F1 |
|---|---|---|---|
| Original notebook (`bert_uncased_L-2_H-128_A-2`, 2 epochs) | 91.0% | not measured | 91.0% |
| **TF-IDF + logistic regression (this app)** | **92.5%** | **87.8%** | **92.5%** |

- When the model is ≥ 80% confident (67% of headlines) it is right **95.8%** of the time.
- Most mistakes: **Business ↔ Sci/Tech** (tech-company and market stories). Sports is easiest (F1 96.9%).
- Training also uses a headline-only copy of each article. That raised headline accuracy from
  82.7% to 88.0% on validation without hurting full articles.

### What was fixed from the first version

| First version | Now |
|---|---|
| README: "~95% accuracy, 3 epochs"; notebook: **91.0% after 2 epochs**, summary "~XX%" | Measured numbers, shown on the site |
| Notebook summary: "most confusion between Business and World" | Measured: Business ↔ Sci/Tech (as the README said) |
| Test set used as `eval_dataset` with `load_best_model_at_end` (model picked on the test set) | Settings chosen on a validation split; test set used once |
| Saved model returned `LABEL_0…LABEL_3` | Topic names everywhere |
| Headline accuracy (what users type) never measured | Reported separately |
| Gradio demo inside the notebook | Deployable web app + API |

### Try an ambiguous headline

Start with “Club signs a new deal”. Compare two longer versions in the batch view.

- “Club signs a new deal with its starting goalkeeper before the final.”
- “Club signs a new deal to refinance its stadium debt at a lower interest rate.”

Compare the Sports and Business probabilities with the short version. In the
single-item view, check which terms account for the change. The
[NewsLens walkthrough](https://aneeqorax.site/work/newslens-ai/) explains what
those scores tell a reviewer about topic selection.

## Deploy

### 1. GitHub
```bash
cd newslens-ai
git init && git add . && git commit -m "NewsLens AI"
git branch -M main
git remote add origin https://github.com/<you>/newslens-ai.git
git push -u origin main
```

### 2. Backend on Render
1. <https://dashboard.render.com> → **New → Blueprint** → choose the repository → **Apply**.
2. Open `https://newslens-api.onrender.com/health` → `"model_loaded": true`.

<details><summary>Manual setup</summary>

New → Web Service: Root Directory `backend`, Build Command `pip install -r requirements.txt`,
Start Command `uvicorn app.main:app --host 0.0.0.0 --port $PORT`, Health Check Path `/health`,
Environment `PYTHON_VERSION=3.12.8`, `ALLOWED_ORIGINS=*`.
</details>

> Keep `scikit-learn==1.9.1`: the saved model only loads reliably with the version that trained it.

### 3. Frontend on Vercel
1. <https://vercel.com/new> → import the repository → **Root Directory:** `frontend`.
2. Environment variables:
   - `VITE_API_URL` = your Render URL, e.g. `https://newslens-api.onrender.com`
   - `VITE_GITHUB_URL` (optional) = link for the GitHub buttons. Default:
     `https://github.com/Huzaima372/Developer-Hub-Corporation-Internship.github.io`
3. **Deploy**, then set `ALLOWED_ORIGINS=https://your-app.vercel.app` on Render.

### 4. (Optional) Add BERT
Open `ml/bert_train_and_export.ipynb` in Colab (T4 GPU) → *Run all* → unzip `bert_model.zip`
into `backend/models/` → push. The notebook checks that the ONNX model matches PyTorch and
that the server's tokenizer matches Hugging Face's. The site uses BERT by default only if it
is more accurate on headlines than TF-IDF; both are always shown side by side.

## API

```bash
curl -X POST https://newslens-api.onrender.com/api/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "NASA discovers pockets of water on Mars"}'
```
→ `label`, `confidence`, `probabilities` for all four topics, `keywords` (words that pushed
towards the label), and every loaded model's answer. `/api/classify-batch` takes
`{"texts": [...]}` (up to 50).

## Run locally
```bash
cd backend && python -m venv venv && source venv/bin/activate
pip install -r requirements.txt && uvicorn app.main:app --reload --port 8000

cd frontend && cp .env.example .env && npm install && npm run dev
```
Retrain: put AG News `train.csv` / `test.csv` in `backend/data/` and run `python -m app.train`.

## Notes
- AG News articles are from about 2004; there are only four topics, so entertainment or health
  stories are forced into the nearest one (with lower confidence).
- Render's free plan sleeps after 15 minutes; the first request can take 30–60 s.

Dataset: Zhang, Zhao & LeCun (2015), *Character-level Convolutional Networks for Text Classification*.
