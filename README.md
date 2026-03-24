# Healthcare

A machine learning project for predicting healthcare utilization and medical expenditure from patient survey data.

The project contains two supervised learning tasks: a regression task for total medical expenditure and a binary classification task for healthcare utilization. The dataset includes 108 features covering demographics, personal factors, and health-related indicators. The project brief emphasizes careful preprocessing, validation-based model selection, and optional analysis such as fairness and explainability.

## Structure

The repository is organized around a reproducible ML workflow:

* `data/` — training and test data
* `notebooks/` — exploration and experimentation
* `src/` — reusable preprocessing and modeling code
* `submissions/` — generated prediction files
* `reports/` — optional analysis or write-up material

This split keeps experimentation flexible while preserving a clean path from raw data to final predictions.

## Running the Project

Typical workflow:

1. inspect and clean the data
2. build preprocessing steps
3. train and compare models
4. validate on a held-out split
5. generate submission files for both tasks

The project is suitable for either notebook-based development or a script-based pipeline, depending on how you prefer to structure experiments.

## Problem Setup

The project asks for two predictions:

* **Total Medical Expenditure** — a continuous regression target
* **Healthcare Utilization** — a binary classification target with labels `LOW` and `HIGH`

The available data is split into training data plus public and private test sets. The evaluation metrics are RMSE for regression and macro F1-score for classification.

## Data Preparation

Because the dataset is partially cleaned, preprocessing is a central part of the solution. Common steps include:

* handling missing values
* encoding categorical variables
* scaling numeric features when needed
* checking for outliers
* selecting useful features before model training

The goal is not just to fit a model, but to keep the pipeline stable and reproducible.

## Modeling Workflow

A strong approach is to treat the two tasks separately:

* one pipeline for regression
* one pipeline for classification

This makes it easier to compare models, tune parameters, and track validation performance without mixing assumptions across tasks.

## Evaluation

| Task           |         Metric |
| -------------- | -------------: |
| Regression     |           RMSE |
| Classification | Macro F1-score |

The public test set provides leaderboard feedback during the semester, while the private test set is used for final evaluation.

## Practitioner Notes

The project brief explicitly encourages looking beyond raw accuracy and considering:

* fairness
* explainability
* robustness
* exploratory analysis

Those aspects make the project more than a standard prediction task and give it long-term value as a portfolio piece.

## Why This Project Matters

This project demonstrates practical experience with:

* tabular machine learning
* preprocessing under imperfect data conditions
* regression and classification workflows
* validation-based model selection
* reproducible result generation
* analysis that goes beyond metrics alone

## Future Improvements

Possible extensions include:

* stronger feature engineering
* model comparison automation
* better calibration for classification
* explainability summaries
* fairness checks across subgroups
* experiment tracking for reproducibility

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**.

See the LICENSE file for details.
