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