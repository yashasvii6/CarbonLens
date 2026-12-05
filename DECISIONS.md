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

