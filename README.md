# FurGood

Fundraising platform for PetFinder.my shelters (Kaggle "AI Fur Good" hackathon).
This repo currently contains the backend, the donor page and the first model:
**length of stay**. A trained model is included in `furgood_backend/artifacts/los/`.

All commands below start from the repo root. The paths contain spaces, so keep the quotes.

```
pet adoption comp/            repo root
├── petfinder_dataset/        competition data (git-ignored, never committed or published)
│   ├── petfinder-adoption-prediction/
│   └── petfinder-pawpularity-score/
├── pets/                     Python virtual environment (git-ignored)
└── furgood_backend/
    ├── docker-compose.yml    Postgres (self-hosted) + API + one-off training job
    ├── .env.example          copy to .env
    ├── artifacts/los/        trained model (created by training)
    └── backend/
        ├── app/              FastAPI service (main.py, db.py, schemas.py, config.py, seed.py)
        ├── web/              donor wall page served at / (index.html, app.css, app.js)
        ├── ml/
        │   ├── features.py   feature engineering shared by training AND serving
        │   ├── los.py        scoring, expected days, funding gap, drivers
        │   ├── train_los.py  grouped CV, baselines, artifact export
        │   ├── care_costs.json  daily cost assumptions (PLACEHOLDERS: replace)
        │   └── synth.py      synthetic data for tests only
        └── tests/            pytest suite (runs on synthetic data)
```

## 1. Get the data

The data lives in `petfinder_dataset/`, which git ignores and which sits outside the
Docker build context, so it is never committed or copied into the image. To download it
(accept the competition rules on Kaggle first):

```bash
pip install kaggle   # needs ~/.kaggle/kaggle.json
kaggle competitions download -c petfinder-adoption-prediction -p petfinder_dataset/
unzip petfinder_dataset/petfinder-adoption-prediction.zip -d petfinder_dataset/petfinder-adoption-prediction
```

The training script expects `petfinder-adoption-prediction/train/train.csv`
(or `train.csv` directly in that folder).

## 2. Run locally without Docker

Uses the `pets` virtual environment in the repo root (create it once with
`python3 -m venv pets`). Training is optional: a trained model is already in the repo.

```bash
source pets/bin/activate
cd furgood_backend/backend
pip install -r requirements-dev.txt

python -m ml.train_los --data-dir "../../petfinder_dataset/petfinder-adoption-prediction" --out-dir ../artifacts/los
pytest -q
uvicorn app.main:app --reload          # SQLite by default; docs at http://localhost:8000/docs
```

The donor wall page is at http://localhost:8000. A new database is empty, so the page
and feed show nothing until pets are added. With the server running, load made-up demo
shelters and pets (scored by the live model, with photos borrowed from matching dataset
listings) with:

```bash
python -m app.seed      # from furgood_backend/backend
```

Photos are served from `petfinder_dataset/petfinder-adoption-prediction/train_images`
(change with `PET_IMAGES_DIR`). They are competition data: fine for a local demo, but
never publish the page with them or copy them into the repo or image. In Docker the
folder is mounted read-only into the API container.

On macOS, if LightGBM fails to load `libomp.dylib`, run `brew install libomp`.

## 3. Run everything in containers

```bash
cd furgood_backend
cp .env.example .env                   # then set POSTGRES_PASSWORD (DATA_DIR defaults to ../petfinder_dataset)
docker compose --profile train build
docker compose run --rm train          # optional (~3 min): writes artifacts/los/ from $DATA_DIR
docker compose up -d --build           # rebuild so the new model is baked into the image
curl localhost:8000/health
```

Then load the demo pets from the host (same venv as above), pointing at the container's port:

```bash
cd backend && python -m app.seed --base-url http://localhost:8000
```

- The database has no published port; only the API container can reach it. Its data
  lives in the `pgdata` volume (`docker compose down -v` deletes it).
- The API listens on `127.0.0.1` only (`API_BIND` in `.env`), because the demo serves
  dataset photos. If port 8000 is taken (for example by a local `uvicorn`), set `API_PORT`.
- Training in the container scores the same as on a Mac (QWK 0.421 against 0.422) but the
  model files differ slightly, so retraining shows as a change in git.

## API

| Method | Path | What it does |
|---|---|---|
| GET  | `/health` | Status and loaded model version |
| GET  | `/api/v1/los/model` | Model card: cross-validated metrics, baselines, segment errors |
| POST | `/api/v1/los/score` | Score any pet without saving it (what judges test) |
| POST | `/api/v1/shelters` | Create a shelter |
| GET  | `/api/v1/shelters` | List shelters with their pet counts |
| POST | `/api/v1/pets` | Create a pet, score it, store the score with the model version |
| GET  | `/api/v1/pets?shelter_id=1&species=cat&status=listed` | List pets with their latest scores, newest first (all filters optional) |
| GET  | `/api/v1/pets/{id}` | Pet with its latest score |
| GET  | `/api/v1/feed?species=dog` | Donor feed: listed pets ranked by funding gap |
| GET  | `/` | Donor wall web page |
| GET  | `/media/pets/{file}` | A pet photo from the local images folder |

`POST /api/v1/pets` takes an optional `photos` list of image file names (first is the
cover); pet detail returns `photo_urls` and feed items a `photo_url`.

Interactive docs: `http://localhost:8000/docs`. The POST routes cannot be opened from the
browser's address bar (that sends a GET and returns 405 Method Not Allowed): use "Try it
out" in the docs, or `curl -X POST`. Lists take `limit` (up to 100) and `offset`.

Each feed item leads with `expected_days` and `expected_days_text` (e.g. "about 55 days
in care"): that is the headline figure for a donor card. `speed_label` is secondary
detail, since most pets fall in the same bucket.

## Model notes (for the writeup)

- **Target:** AdoptionSpeed 0-4. LightGBM multiclass gives class probabilities.
- **Expected days in care** = Σ p(class) × representative days per class (`care_costs.json`).
  Class 4 is censored ("not adopted after 100 days"), so its 150-day value is an
  assumption; test sensitivity in the notebook.
- **Speed label** shown to donors = the AdoptionSpeed bucket the expected days fall in
  (≤1 day, ≤7, ≤30, ≤100, over 100). The QWK-tuned cutoffs are used only for the
  competition metric: they bunch classes 2-4 together, so as a label they would call a
  puppy expected to stay ~86 days "not adopted after 100 days".
- **Funding gap** = expected days × daily cost (species, size) × number of pets.
- **Photo features from Google Vision results** (`ml/image_meta.py`): label confidence,
  whether the animal is clearly in shot, framing, resolution, brightness, colourfulness,
  text or people in the photo, plus a stacked score over the photos' label words. The
  dataset includes these results for every photo. A live listing only has them if its
  photos were analysed (in this demo, photos borrowed from the dataset are); otherwise
  they are missing and the model treats the pet like a listing without usable photos.
  The sentiment files (Google Natural Language on the description) are still unused.
- **Features:** listing fields, breed popularity and age-for-breed, description signals
  (length, language, urgency and health words), 16 TF-IDF/SVD text dimensions, and a
  stacked text score: a Ridge model on word + character TF-IDF of name and description.
  Rows the tree trains on always get that score out-of-fold (grouped by rescuer).
- **Validation:** StratifiedGroupKFold grouped by RescuerID; early stopping on a separate
  grouped slice; QWK cutoffs cross-fitted by distribution matching (steadier than an
  optimiser search); baselines are majority class and tabular logistic regression.
  Results go into `artifacts/los/meta.json`.
- **Current results (5-fold, by rescuer):** QWK 0.422, log loss 1.328.
  Progress, all scored the same way: first model QWK 0.380 / log loss 1.357; tuned
  trees + listing features + stacked text score 0.383 / 1.346; + photo features 0.422 /
  1.328. QWK moves about ±0.01 between random fold splits; the photo gain held on two
  different splits (+0.039 and +0.029).
- **Drivers** are LightGBM feature contributions to the "not adopted after 100 days"
  class, merged into plain-language factors.

## Future work: photo understanding in the browser

The demo reads photo features from the Google Vision results that ship with the
dataset (`ml/image_meta.py`). A real deployment would not want to pay for a Vision API
call per photo, or to put PyTorch (about 1 GB) in the API image. The plan instead:

- Export a small pretrained image model (for example MobileNetV3 or EfficientNet-Lite,
  a few MB once quantised) to ONNX and run it **in the shelter's browser** with ONNX
  Runtime Web (WebGPU when available, WebAssembly on CPU otherwise).
- When a shelter uploads a pet's photos, the page computes a compact embedding for each
  and sends only those numbers with the listing. The API needs no GPU and no new
  heavy dependencies; the model trains on the same embeddings computed offline.
- This runs once per new pet, so even a slow phone CPU (a second or two per photo) is
  fine.

## Data rules

The competition data is licensed for competition use only and must not be redistributed.
It lives in `petfinder_dataset/`, which git ignores. Training also writes
`oof_predictions.csv` (every training PetID with its true label and prediction): it is
git-ignored and kept out of the Docker image. The saved feature builder keeps no
per-row training values. Do not scrape the live PetFinder.my site.
