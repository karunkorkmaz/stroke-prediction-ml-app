\# 🧠 Stroke Prediction Machine Learning App



\## Educational Healthcare Machine Learning Proof-of-Concept



This project is an educational machine learning proof-of-concept for stroke prediction using a public healthcare dataset.



The goal of the project is to demonstrate a complete end-to-end supervised machine learning workflow, from dataset inspection and exploratory data analysis to model training, model comparison, and Streamlit app deployment.



The project focuses on strong machine learning fundamentals and first principles rather than building a more complex agentic AI or RAG-based system.



\---



\## 👨‍⚕️ Developer



\*\*Karun Korkmaz, MD\*\*  

\*\*Cardiac Surgeon \& Clinical Cardiac Physiologist\*\*



\---



\## 🎯 Project Objective



The objective is to predict whether a patient belongs to one of two classes:



\- `0 = No stroke`

\- `1 = Stroke`



The project uses demographic and clinical variables such as:



\- Age

\- Gender

\- Hypertension

\- Heart disease

\- Average glucose level

\- BMI

\- Smoking status

\- Work type

\- Residence type

\- Marital status



\---



\## 🧠 Why This Project?



This project was chosen to demonstrate fundamental machine learning principles in a healthcare context.



Instead of building a more advanced agentic AI or RAG project, this project focuses on:



\- Understanding the dataset

\- Performing exploratory data analysis

\- Handling missing values

\- Managing class imbalance

\- Building preprocessing pipelines

\- Training multiple machine learning models

\- Evaluating models with clinically relevant metrics

\- Understanding why accuracy alone can be misleading

\- Creating an interpretable educational Streamlit app



The dataset is highly imbalanced, because stroke cases are much rarer than non-stroke cases. This makes the project especially useful for learning healthcare ML evaluation.



\---



\## 📊 Models Used



Four machine learning models were trained and compared:



1\. Logistic Regression

2\. K-Nearest Neighbors Classifier

3\. Random Forest Classifier

4\. XGBoost Classifier



\---



\## ⚖️ Main Educational Lesson



A major lesson from this project is that \*\*accuracy alone can be misleading\*\* in imbalanced healthcare datasets.



For example, the KNN model achieved high accuracy but failed to detect stroke cases. This demonstrates why metrics such as recall, precision, F1-score, ROC-AUC, and PR-AUC are important.



\---



\## 📈 Evaluation Metrics



The models were evaluated using:



\- Accuracy

\- Precision

\- Recall / Sensitivity

\- F1-score

\- ROC-AUC

\- PR-AUC

\- Confusion matrix

\- Prediction time



In healthcare screening-style problems, recall is often especially important because missing true positive cases can be clinically serious.



\---



\## 🏆 Model Comparison Summary



In this proof-of-concept:



\- Logistic Regression achieved good recall but produced many false positives.

\- KNN achieved high accuracy but detected no stroke cases.

\- Random Forest behaved similarly to Logistic Regression.

\- XGBoost showed the best overall balance among the sensitive models.



XGBoost preserved high recall while reducing false positives compared with Logistic Regression and Random Forest.



\---



\## 🖥️ Streamlit App Features



The Streamlit app allows users to:



\- Select one of four trained models

\- Enter patient-level variables

\- Generate a stroke prediction

\- View predicted stroke probability

\- View prediction time

\- View selected model metrics

\- Compare all models side by side

\- Explore interactive model-comparison charts

\- Read educational metric explanations



\---



\## 📁 Project Structure



```text

stroke\_prediction\_project/

│

├── app.py

├── app2.py

├── create\_notebooks.py

├── requirements.txt

├── README.md

├── .gitignore

│

├── data/

│   ├── raw/

│   │   └── healthcare-dataset-stroke-data.csv

│   └── processed/

│       ├── X\_train.csv

│       ├── X\_test.csv

│       ├── y\_train.csv

│       └── y\_test.csv

│

├── models/

│   ├── logistic\_regression\_model.pkl

│   ├── logistic\_regression\_metrics.csv

│   ├── knn\_model.pkl

│   ├── knn\_metrics.csv

│   ├── random\_forest\_model.pkl

│   ├── random\_forest\_metrics.csv

│   ├── random\_forest\_feature\_importance.csv

│   ├── xgboost\_model.pkl

│   ├── xgboost\_metrics.csv

│   ├── xgboost\_feature\_importance.csv

│   └── model\_comparison.csv

│

├── notebooks/

│   ├── 01\_dataset\_inspection.ipynb

│   ├── 02\_eda\_stroke\_dataset.ipynb

│   ├── 03\_preprocessing\_and\_splitting.ipynb

│   ├── 04\_logistic\_regression\_model.ipynb

│   ├── 05\_knn\_classifier\_model.ipynb

│   ├── 06\_random\_forest\_model.ipynb

│   ├── 07\_xgboost\_model.ipynb

│   └── 08\_model\_comparison.ipynb

│

└── reports/

