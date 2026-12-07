# CarbonLens - Technical Decision Log

**Project:** CarbonLens  
**Type:** Independent Student Project  
**Author:** Yashasvi Giduthuri  
**Status:** In Development

## Purpose

This document records the technical and architectural decisions made during the development of CarbonLens.

Each decision will include its reasoning, alternatives considered, and known limitations.

## Decision 001: Project Architecture

**Status:** Accepted

**Decision:** Use a modular Python project structure with separate directories for data generation, feature engineering, machine learning models, API development, and green AI measurement.

**Reasoning:** Separating responsibilities improves readability, maintainability, testing, and future development.

**Alternatives considered:** Keeping all Python files in a single directory.

**Trade-offs:** A modular structure requires more initial organisation but makes the project easier to extend and maintain.

## Decision 002: Synthetic SAP-Style Dataset

- **Date:** 05-12-2026
- **Status:** Accepted
- **Context:** CarbonLens needs procurement records in an SAP-like structure to estimate emissions. I don't have access to real company SAP data, and what is publicly available is limited or not structured for emission analysis.
- **Decision:** Generate a synthetic dataset structured around simplified SAP procurement tables (`EKKO`, `EKPO`, `MARA`, `LFA1`) rather than waiting on real company data.
- **Reasoning:** It lets me build and test the full data pipeline, emission mapping, and ML models from scratch while learning how procurement tables relate to each other.
- **Alternatives considered:**
  - SAP's API Business Hub sandbox. I did not use it as the main source because I could not get access to it in the time I had. I may revisit it later to compare my schema against SAP's real field names.
  - A generic non-SAP retail or procurement dataset from Kaggle. I did not choose it because it would not follow SAP table structure, which is part of what I want to learn and show.
- **Trade-offs and limitations:**
  - Synthetic data may not capture messy real-world cases such as missing units, typos, or unusual vendor behaviour.
  - If I generate labels or features from the same formula the model later tries to predict, the model can look better than it really is (circularity).
   - My table and column names are a simplified subset based on my own understanding of SAP MM. I have not verified them against SAP documentation, so they may differ from a real system.
- **Mitigation:** Generate the "true" emissions with a process separate from the features the model sees, for example by adding noise and hidden factors. Keep a test set the generator logic never touched. Report all results as performance on synthetic data, not real-world accuracy.

## Decision 003: Which SAP columns made the cut

- **Date:** 2026-12-05
- **Status:** Accepted
- **Context:** Real SAP tables have hundreds of columns. CarbonLens only needs enough to answer one question: how much carbon is behind this purchase line?
- **Decision:** Keep five small tables and only the columns that earn their spot. `EKKO` (PO number, vendor, date, currency, company code), `EKPO` (line number, material, text, quantity, unit, price, net value, plant, material group), `MARA` (material, group, type, unit), `MAKT` (material description) and `LFA1` (vendor, name, country, city).
- **Reasoning:** Material group, quantity and unit are the physical story, which is what emissions follow. Price and net value let me compare spend-based estimates against quantity-based ones. Vendor country gives the supply chain a place to be dirtier or cleaner. The order date lets me split train and test by time. Everything else (delivery schedules, invoices, goods receipts) would add work without helping the question.
- **Alternatives considered:** Copying the full SAP tables (way too much to generate honestly) or flattening everything into one big CSV (it would hide the header/line structure I wanted to learn).
- **Trade-offs and limitations:** This is my simplified version of SAP MM, written from my own understanding and not checked against SAP's documentation. Everything is in INR, so there is no currency conversion. The model never sees the vendor's name, only the country.

## Decision 004: Two environments, on purpose

- **Date:** 2026-12-06
- **Status:** Accepted
- **Context:** My API tests passed in a fresh environment but four of them crashed in my main one, with a TypeError from inside FastAPI's own telemetry code. The main environment also had MLflow, CodeCarbon and XGBoost installed.
- **Decision:** Keep `.venv` for experiments (`requirements.txt`) and a slim `.venv-api` for the service (`requirements-api.txt`). Docker and CI install only the slim list.
- **Reasoning:** The API doesn't need any of the training tools, so it shouldn't carry them. Smaller image, fewer surprises. My guess is that MLflow's OpenTelemetry packages clashed with FastAPI, but I never proved that.
- **Alternatives considered:** Hunting down and pinning the exact conflicting OpenTelemetry versions (I didn't try this) or putting everything in one environment and living with the failing tests.
- **Trade-offs and limitations:** Two dependency lists to keep up to date. The model is trained in one environment and loaded in another, so their scikit-learn versions have to stay compatible or the saved model could misbehave.

## Decision 005: The "greenest good-enough" rule for picking the served model

- **Date:** 2026-12-06
- **Status:** Accepted
- **Context:** I measured four models for accuracy and for the carbon cost of training them. I needed a clear rule for which one the API serves, so I wasn't just picking my favourite.
- **Decision:** Find the best median error, keep every model within 1 percentage point of it, and serve the one with the lowest training CO2. The rule and its result are saved in `models/model_card.json`.
- **Reasoning:** Tiny accuracy gaps aren't worth big carbon differences. The 1-point tolerance is a judgment call, not a law of nature.
- **Alternatives considered:** Always serving the most accurate model, always serving the lowest-carbon model, or a weighted score mixing the two.
- **Trade-offs and limitations:** On this data every rule would pick `linear_ridge`, so my results can't tell the rules apart yet; the rule only matters if the data gets harder. The carbon numbers come from single CodeCarbon runs on one laptop, and the rule looks at training cost only, not inference.

