
# Part 3 - Machine Learning and AI

## Project Overview
This part uses machine learning to predict traffic
volume, analyse traffic conditions and recommend
suitable travel periods.

## Dataset
The project uses the Metro Interstate Traffic
Volume dataset.

The original dataset has 48,204 records.
After cleaning, 48,187 records remain.

No real accident dataset was provided.
A proxy accident-risk label was created using
congestion levels and adverse weather conditions.
This label does not represent actual accidents.

## Tools Used
Python, Pandas, NumPy, Scikit-learn, Matplotlib,
SHAP, MLflow, Flask and GitHub.

## Project Files
- supervised_models.py - Regression and classification
- unsupervised_learning.py - Clustering and association rules
- deep_learning.py - Neural network and SHAP
- mlflow_tracking.py - Experiment tracking
- recommendation_system.py - Travel-time recommendations
- deployment_app.py - Flask deployment simulation
- monitoring.py - Model monitoring
- models/ - Saved machine learning models
- mlflow.db - MLflow experiment database
- responsible_ai_report.pdf - Responsible AI discussion
- final_capstone_report.pdf - Final report

## How to Run
Run these commands from the main project folder.

python Part3_machine_learning/supervised_models.py
python Part3_machine_learning/unsupervised_learning.py
python Part3_machine_learning/deep_learning.py
python Part3_machine_learning/mlflow_tracking.py
python Part3_machine_learning/recommendation_system.py
python Part3_machine_learning/deployment_app.py --test
python Part3_machine_learning/monitoring.py

Run the Part 2 pipeline and feature engineering
scripts first if the processed datasets are missing.

## Model Evaluation
Regression models were evaluated using MAE and R2.

Classification models were evaluated using
accuracy, precision, recall, F1 and ROC AUC.

## Logging
Python logging records model training,
processing activities, warnings and errors.

Log files are saved inside the Part3_machine_learning
folder.

## Limitations
The dataset covers one traffic corridor.
The models use historical traffic information.
The classification risk label is a proxy, not
an actual accident prediction.
The deployment is a simulation, not a live system.
