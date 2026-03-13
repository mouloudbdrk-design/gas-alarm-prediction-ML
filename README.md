# Gas Alarm Level Prediction — Machine Learning Project

## Project Overview

This project focuses on predicting gas alarm levels from industrial sensor data.
The objective is to build a Machine Learning model capable of estimating 23 alarm levels simultaneously based on measurements collected from multiple chemical sensors.

This is a multi-output regression problem with strong real-world constraints:

* Highly imbalanced targets
* Rare but critical extreme values
* Strong correlations between spatially close sensors
* Environmental influence such as humidity

The final goal is to minimize a weighted RMSE metric designed to penalize dangerous situations more heavily.

---

## Challenge Context

The project was developed as part of a data science challenge focused on industrial safety monitoring.

The dataset contains:

* Sensor measurements (M1 … Mn)
* Environmental variables (for example humidity)
* 23 target variables representing alarm levels (c01 … c23)

The evaluation metric is a weighted Root Mean Squared Error where higher alarm levels receive larger penalties to reflect safety risks.

---

## Dataset Description

The data is split into:

* `x_train.csv` — sensor measurements for training
* `y_train.csv` — alarm levels for training
* `x_test.csv` — sensor measurements for prediction

Important characteristics of the dataset:

* Extreme values correspond to gas detection events and must be preserved
* Sensors have very different numerical scales
* Some sensors are physically close and strongly correlated
* Targets are multi-output and imbalanced

---

## Methodology

### Data Preparation

* Removal of the ID column since it does not carry predictive information
* Preservation of extreme values because they correspond to critical safety situations
* Train/validation split for model evaluation
* Implementation of the weighted RMSE challenge metric

---

### Feature Engineering

Exploratory Data Analysis revealed strong correlations between two main sensor groups:

* Group 1: M4 to M7
* Group 2: M12 to M15

To better capture spatial and physical behavior, several engineered features were created.

Group statistics were computed such as:

* Mean exposure level
* Minimum and maximum response
* Amplitude representing spatial dispersion

Local gradients were introduced by computing differences between neighboring sensors in order to capture localized gas concentration variations.

Environmental interactions were also added by multiplying sensor measurements with humidity. This allows the model to learn indirect environmental effects on sensor responses.

These engineered features significantly improved model performance.

---

### Modeling Approach

Several Random Forest configurations were evaluated:

* A baseline small forest model
* An enriched model using engineered features
* A larger forest with increased number of trees and depth

The final selected model is a RandomForestRegressor with:

* 100 trees
* Maximum depth equal to 12
* Minimum leaf size equal to 20

The model performs multi-output regression, predicting all alarm levels simultaneously.

Model selection was guided using validation performance and stability analysis rather than exhaustive hyperparameter search.

---

### Evaluation Strategy

Model performance was assessed using:

* Weighted RMSE metric
* Train/validation split
* RMSE analysis per target
* Correlation analysis between targets

This allowed identification of targets that are easier to predict and those that are more difficult due to noise or weaker signal.

---

## Final Model

The final model is trained on the full training dataset using enriched features.

It is saved in:

```
models/best_model.pkl
```

This ensures reproducibility, faster reuse without retraining, and readiness for deployment or further experimentation.

---

## How to Run the Project

Install dependencies:

```
pip install -r requirements.txt
```

Run training and prediction:

```
python main.py
```

This script will:

* Load the dataset
* Generate engineered features
* Train the final Random Forest model
* Evaluate validation performance
* Save the trained model
* Generate the submission file

---

## Project Structure

```
project/
│
├── notebooks/
│   ├── EDA.ipynb
│
├── src/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── evaluate.py
│   ├── metric.py
│
├── models/
│   ├── best_model.pkl
│
├── main.py
├── requirements.txt
└── README.md
```

---

## Key Takeaways

* Feature engineering based on physical understanding of sensors was essential for improving performance
* Preserving extreme values was necessary to correctly model safety-critical situations
* Model stability was prioritized over marginal performance gains
* Multi-output Random Forest proved to be robust for this industrial regression problem

---

## Author

Machine Learning project developed as part of a Master’s degree specialization in IoT Systems and Data Science.
