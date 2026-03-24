# 🏋️ Playtron — AI-Powered Sports Injury Risk Prediction Platform

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/Flask-3.x-black?style=flat-square&logo=flask" />
  <img src="https://img.shields.io/badge/Scikit--Learn-1.7-orange?style=flat-square&logo=scikit-learn" />
  <img src="https://img.shields.io/badge/Claude%20API-Anthropic-blueviolet?style=flat-square" />
  <img src="https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat-square&logo=docker" />
  <img src="https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?style=flat-square&logo=github-actions" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" />
</p>

<p align="center">
  <b>Playtron</b> predicts an athlete's injury risk using machine learning, explains <i>why</i> using SHAP, classifies the likely injury type, generates a downloadable PDF risk report, and provides personalized recovery advice via an AI chatbot powered by Claude.
</p>

---

## 📸 Demo

> _Screenshots / GIF coming soon_

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔴 **Injury Risk Prediction** | Binary High / Low risk classification with probability score |
| 🦵 **Injury Type Classification** | Predicts Lower Body, Upper Body, Spine & Core, or No Injury |
| 🧠 **SHAP Explainability** | Top 6 risk factors explained per prediction — not a black box |
| 📄 **PDF Risk Report** | Downloadable one-page report with risk score, factors & recommendations |
| 🤖 **AI Chatbot (Claude)** | Personalized sports medicine advice using the athlete's own risk context |
| 📊 **Analytics Dashboard** | Risk trends, top injury factors, and prediction history |
| 🐳 **Docker Support** | Fully containerized — runs anywhere with one command |
| ⚙️ **CI/CD Pipeline** | GitHub Actions workflow for automated testing and deployment |

---

## 🧠 Model Performance

Two independent Random Forest models power Playtron:

### Injury Risk Model (Binary Classification)

| Model | Accuracy | ROC-AUC | F1 Score | CV Mean |
|---|---|---|---|---|
| **Random Forest** ✅ | 95.83% | **0.9525** | 0.9296 | 0.9641 |
| LightGBM | 96.67% | 0.9406 | 0.9444 | 0.9589 |
| XGBoost | 95.83% | 0.9374 | 0.9296 | 0.9637 |
| Gradient Boosting | 95.00% | 0.9288 | 0.9143 | 0.9637 |
| Logistic Regression | 76.67% | 0.8405 | 0.6216 | 0.8607 |

> Random Forest selected as the final model based on highest ROC-AUC.

### Injury Type Model (Multi-Class Classification)
- 4 classes: Lower Body, Upper Body, Spine & Core, No Injury
- SMOTE applied for class balancing
- 19 features (15 raw + 4 engineered)

### Top SHAP Features (What drives risk most)