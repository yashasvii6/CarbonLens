# 🌍 CarbonLens

[![CI](https://github.com/yashasvii6/CarbonLens/actions/workflows/ci.yml/badge.svg)](https://github.com/yashasvii6/CarbonLens/actions/workflows/ci.yml)

**A small machine-learning project that estimates the carbon behind a purchase order, and keeps an honest receipt for what the estimating itself costs.**

> **A gentle disclaimer, up front:** CarbonLens is a student project. Every record in it is synthetic, and the emission factors are illustrative placeholders. It demonstrates that the pipeline works. It does not describe any real company's footprint.

## The story in one minute

Every purchase has a hidden carbon price: the steel, the laptops, the cardboard boxes. Companies keep the evidence in purchasing tables, and I wanted to see how far machine learning could read that evidence.

Then a second question tugged at me, one that most projects politely skip: **what does the AI itself cost?** Training a model draws electricity, and electricity has a carbon price too. So CarbonLens weighs both on the same scale: how accurate each model is, and how much carbon it took to teach it.

## The plot twist

Four models went head to head. They finished nearly neck and neck on accuracy, and nowhere near each other on appetite:

| Model | Typical error per line | Carbon to train (one fit) | Carbon per 1,000 predictions |
|---|---|---|---|
| linear_ridge | 9.9% | 0.38 mg | 0.018 mg |
| gb_small | 11.1% | 0.72 mg | 0.035 mg |
| xgboost | 10.5% | 3.40 mg | 0.027 mg |
| gb_full | 10.5% | 13.61 mg | 0.085 mg |

The hungriest model consumed roughly **35 times** the carbon of the leanest, for no gain in accuracy. Readings come from CodeCarbon, using an estimate of India's power grid, on a single laptop. Each model studied older orders and was then graded on 2026 orders it had never seen.

The API serves whichever model wins a simple, fair rule: *the lowest-carbon model that stays within one percentage point of the best accuracy.* Today, that is `linear_ridge`.

**Does the AI earn back its own carbon?** At this scale, comfortably. The models' footprint is a vanishing sliver of the emissions they estimate (about 3e-11 % to 1e-9 %). Bigger models, vast volumes, or constant retraining would change that arithmetic.

![Accuracy versus carbon cost](reports/accuracy_vs_carbon.png)

*The vertical axis is zoomed in on purpose, so every dot sits within about a percentage point of the rest. The real drama is the horizontal gap.*

## A quick tour

| The estimator | The green benchmark | The API docs |
|---|---|---|
| ![Estimator](docs/images/estimator.png) | ![Green AI benchmark](docs/images/green_benchmark.png) | ![API docs](docs/images/api_docs.png) |

## Under the hood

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

- **The data.** A script of mine builds simplified versions of five SAP purchasing tables. The "true" emissions come from hidden factors (a vendor-country multiplier plus noise) and live in their own file, so the models never glimpse the formula behind their answers.
- **The split.** Time decides it. Models learn from earlier orders and are graded on later ones, the way real life would grade them.
- **The pick.** `train_final.py` reads the measured results and applies the one-point rule. The choice and its reasoning are saved in `models/model_card.json`.

## Kick the tires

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

## What lives where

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

## The fine print (candidly)

I would rather you heard these from me than found them yourself:

- **The data is synthetic.** A script I wrote produced it, and it has none of the mess of real purchasing records: missing units, typos, eccentric vendors.
- **The SAP part is a sketch.** Table and column names (EKKO, EKPO, MARA, LFA1, MAKT) come from my own understanding of SAP's purchasing module and have not been checked against SAP's documentation.
- **The emission factors are placeholders.** They are illustrative, not published DEFRA or EPA figures, so every emission number here is an estimate.
- **The simple model wins partly by design.** I generated emissions with a tidy multiplicative pattern and small price noise, which a linear model reads with ease. Real data could reshuffle the leaderboard.
- **The energy readings are rough.** CodeCarbon estimates power draw from the machine and the grid, and the readings include a little start-and-stop overhead. Each number comes from a single run; repeating the runs and reporting the spread is on my to-do list.

## Confessions and facepalms

- **The API tests blew up, and it wasn't my code.** Four API tests crashed with a TypeError from deep inside FastAPI's own telemetry module, while the five logic tests passed without drama. My guess is that MLflow's OpenTelemetry packages and FastAPI didn't get along in the same environment. It's only a guess, and I never proved it. A fresh environment with just the API packages passed all nine tests, so CarbonLens now lives in two: `.venv` for messy experiments and `.venv-api` for the service. Docker got a tiny, clean install list out of the deal.
- **I edited one file in two places and Git called me out.** I changed `DECISIONS.md` on github.com, then pushed from my laptop. Git refused ("fetch first") because GitHub held a commit my computer had never seen. `git pull` settled it. Now I edit locally, and if I ever touch the website, I pull first.
- **My models were suspiciously good.** Every model landed near 10% error with an R² close to 0.99. Naturally: I generated the data with a simple formula and a pinch of noise, so even a linear model can see straight through it. I keep the true emissions in a separate file so the models never peek, and I say plainly here that the accuracy comes from easy data.
- **Smaller facepalms.** VS Code kept opening my entire user folder instead of the project, so Git insisted it wasn't a repository. I also pasted an old project's README over this one by accident (my Downloads folder had one lying around). Nothing was committed yet, so `git restore` undid it. New habit: `git status` before every commit.

## Standing on the shoulders of giants

None of this is a new idea. People have been estimating supply-chain emissions with machine learning, and measuring what AI costs the planet, for a good while. This repository is my small, hands-on version of both, assembled from scratch to learn how the pieces fit.

<!-- Verify every title and link below before sharing the repo widely. -->
- MIT Sustainability, work on estimating Scope 3 Category 1 emissions with machine learning and LLMs: https://sustainable.mit.edu/?p=206
- Research on predicting Scope 3 emissions with machine learning: https://arxiv.org/abs/2308.01741
- Schwartz et al., *Green AI* (2019): https://arxiv.org/abs/1907.10597
- Strubell et al., *Energy and Policy Considerations for Deep Learning in NLP* (2019): https://arxiv.org/abs/1906.02243
- CodeCarbon, the energy tracker I used: https://codecarbon.io
- Dataroots, on tracking carbon emissions during MLOps: https://medium.com/dataroots/tracking-carbon-emission-during-mlops-18331b7cabdf

## About me

I'm Yashasvi Giduthuri, a computer science student at MGIT, Hyderabad. This is the project where I learned that a model's carbon bill is worth reading before you sign it.