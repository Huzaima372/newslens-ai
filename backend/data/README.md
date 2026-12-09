# Training data (not committed)

Only needed to **retrain**; the trained model is already in `backend/models/`.
Put the AG News CSVs here (`train.csv`, `test.csv`, columns: class 1-4, title, description),
e.g. from https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv, then run
`python -m app.train` from `backend/` (about 3 minutes).
