# 🌍 CarbonLens

[![CI](https://github.com/yashasvii6/CarbonLens/actions/workflows/ci.yml/badge.svg)](https://github.com/yashasvii6/CarbonLens/actions/workflows/ci.yml)

**What if every AI model had to show its carbon receipt?**
CarbonLens estimates the emissions behind purchase orders and tracks what the estimating itself costs, so accuracy and carbon sit side by side.

*Built on synthetic, SAP-style data with illustrative emission factors, so the whole pipeline is open, shareable and reproducible.*

## ✨ Highlights

- **Reads SAP-style purchasing tables** (EKKO, EKPO, MARA, MAKT, LFA1) and estimates the emissions of every purchase-order line.
- **Weighs the AI itself.** CodeCarbon and MLflow record the energy and CO₂ of training and running each model.
- **Chooses a model with a carbon-aware rule:** the greenest one that stays within one percentage point of the best accuracy.
- **Ships like a real service:** FastAPI, nine automated tests, a Docker image, GitHub Actions CI, and a Streamlit dashboard.

## 📊 The headline result

Four models went head to head. They finished almost neck and neck on accuracy, and nowhere near each other on carbon:

| Model | Typical error per line | Carbon to train (one fit) | Carbon per 1,000 predictions |
|---|---|---|---|
| linear_ridge | 9.9% | 0.38 mg | 0.018 mg |
| gb_small | 11.1% | 0.72 mg | 0.035 mg |
| xgboost | 10.5% | 3.40 mg | 0.027 mg |
| gb_full | 10.5% | 13.61 mg | 0.085 mg |

The hungriest model used about **35× the carbon** of the leanest one, with no gain in accuracy. Models learned from earlier orders and were graded on 2026 orders they had never seen. Readings come from CodeCarbon, using an estimate of India's power grid, on one laptop. Because the synthetic data has a tidy structure, simple models shine here; messier real data may shuffle the leaderboard.

**Does the AI earn back its own carbon?** At this scale, comfortably: the models' footprint is a vanishing sliver (about 3e-11 % to 1e-9 %) of the emissions they estimate. Bigger models, huge volumes, or constant retraining would change that arithmetic, which is exactly why it's worth measuring.

![Accuracy versus carbon cost](reports/accuracy_vs_carbon.png)

*The vertical axis is zoomed in on purpose. The story is the horizontal gap.*

## 👀 A quick tour

| The estimator | The green benchmark | The API docs |
|---|---|---|
| ![Estimator](docs/images/estimator.png) | ![Green AI benchmark](docs/images/green_benchmark.png) | ![API docs](docs/images/api_docs.png) |

## 🛠️ How it works

```
 generate_data.py ──► SAP-style tables (LFA1, MARA, MAKT, EKKO, EKPO)
        │               + the true emissions, locked in a separate file
        ▼
 train_baseline.py ──► spend-based vs quantity-based vs learned models
        ▼
 train_green.py ──► CodeCarbon + MLflow: accuracy AND carbon cost per model
        ▼
 train_final.py ──► the carbon-aware pick ──► models/carbonlens_model.joblib
        ▼
 FastAPI (/health, /predict) ──► Docker ──► GitHub Actions
        ▼
 Streamlit dashboard
```

- **The data.** A script builds simplified versions of five SAP purchasing tables. The "true" emissions come from hidden factors (a vendor-country multiplier plus noise) and live in their own file, so the models never see the formula behind their answers.
- **The split.** Time decides it: models learn from earlier orders and are graded on later ones, the way real life would grade them.
- **The pick.** `train_final.py` reads the measured results and applies the one-point rule. The choice and its reasoning are saved in `models/model_card.json`.

## 🚀 Try it yourself

Two Python environments, kept apart on purpose: a roomy one for experiments (MLflow, CodeCarbon, XGBoost) and a lean one for the API.

```bash
# the experiments
python -m venv .venv
.venv\Scripts\Activate.ps1            # Windows PowerShell
pip install -r requirements.txt

python src/data_gen/generate_data.py --n-pos 3000 --seed 42
python src/models/train_baseline.py
python -m src.models.train_green
python -m src.models.train_final
streamlit run dashboard/dashboard_app.py

# the API and its tests
python -m venv .venv-api
.venv-api\Scripts\Activate.ps1
pip install -r requirements-api.txt pytest httpx
python -m pytest
uvicorn src.api.main:app --reload     # interactive docs at http://127.0.0.1:8000/docs

# the API in a container
docker build -t carbonlens-api .
docker run --rm -p 8000:8000 carbonlens-api
```

Ask it about a purchase:

```json
POST /predict
{"MATKL": "STEEL", "MEINS": "KG", "MENGE": 500, "NETPR": 75.0,
 "LAND1": "IN", "WERKS": "1000", "month": 6}
```

## 🗂️ What lives where

```
src/data_gen/     the synthetic SAP-style data generator
src/models/       baseline, green (CodeCarbon + MLflow) and final training
src/api/          the FastAPI service and its prediction logic
dashboard/        the Streamlit app
tests/            nine automated tests (prediction logic and the API)
models/           the saved model and its model card
reports/          measured results and charts
DECISIONS.md      the reasoning behind the choices I made
```

## 🔭 Scope and roadmap

**This version is a proof of concept.** It's built on synthetic data, uses placeholder emission factors, and follows a simplified SAP schema based on my own understanding of SAP's purchasing module (the field names haven't been checked against SAP's documentation). Energy readings are CodeCarbon estimates from single runs. That keeps every number reproducible and every claim in this README honest.

**Next on the roadmap:**
- swap the placeholder factors for published public ones (DEFRA, EPA);
- make the synthetic data messier: missing units, price swings, mislabelled materials;
- repeat the energy measurements and report the spread;
- cross-check the SAP field names against SAP's documentation;
- put a live demo online.

## 🧠 Lessons from the build

- **One environment is not enough.** Four API tests crashed with a TypeError from inside FastAPI's own telemetry code, while the five logic tests passed. My best guess is that MLflow's OpenTelemetry packages and FastAPI didn't get along in the same environment (a guess I never proved). A fresh environment with only the API packages passed all nine tests, so CarbonLens now lives in two: `.venv` for experiments and `.venv-api` for the service. Docker got a tiny, clean install list out of the deal.
- **Edit in one place.** I changed `DECISIONS.md` on github.com, then pushed from my laptop, and Git rightly refused ("fetch first"). `git pull` settled it. Now I edit locally, and pull first if I ever touch the website.
- **Results that look too good deserve a second look.** Every model landed near 10% error with an R² close to 0.99, because the data I generated follows a simple formula. I keep the true emissions in a separate file so the models never peek, and I say openly that the accuracy comes from tidy data.
- **`git status` before every commit.** It saved me from a wrong README, a stray screenshot, and a project opened in the wrong folder. A small habit that earns its keep.

## 📚 Built on great work

None of this is a new idea. People have been estimating supply-chain emissions with machine learning, and measuring what AI costs the planet, for a good while. This repository is my small, hands-on version of both, assembled from scratch to learn how the pieces fit.

<!-- Verify every title and link below before sharing the repo widely. -->
- MIT Sustainability, work on estimating Scope 3 Category 1 emissions with machine learning and LLMs: https://sustainable.mit.edu/?p=206
- Research on predicting Scope 3 emissions with machine learning: https://arxiv.org/abs/2308.01741
- Schwartz et al., *Green AI* (2019): https://arxiv.org/abs/1907.10597
- Strubell et al., *Energy and Policy Considerations for Deep Learning in NLP* (2019): https://arxiv.org/abs/1906.02243
- CodeCarbon, the energy tracker I used: https://codecarbon.io
- Dataroots, on tracking carbon emissions during MLOps: https://medium.com/dataroots/tracking-carbon-emission-during-mlops-18331b7cabdf

## 👋 About me

I'm Yashasvi Giduthuri, a computer science student at MGIT, Hyderabad. This is the project where I learned that a model's carbon bill is worth reading before you sign it.