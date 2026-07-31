# Cardiovascular Disease Risk Prediction

An end-to-end Machine Learning project that predicts the risk of cardiovascular disease using demographic, health, and lifestyle-related factors. The project covers the complete machine learning workflow, including data preprocessing, exploratory data analysis, categorical encoding, feature scaling, multi-model comparison, hyperparameter tuning, model evaluation, and deployment using Streamlit on Hugging Face Spaces.

---

## Live Demo

🔗 **Live Application:**
https://huggingface.co/spaces/Sonu019/Sonu_Saini

---

## Project Overview

Cardiovascular diseases are among the leading causes of death worldwide. Early identification of individuals who may be at higher risk can support preventive healthcare, timely medical attention, and lifestyle interventions.

The goal of this project is to develop a machine learning-based cardiovascular disease risk prediction system that takes various patient health and lifestyle characteristics as input and predicts whether the individual is likely to be at risk of cardiovascular disease.

The project focuses particularly on achieving a high **Recall** for the positive class because, in a healthcare screening context, identifying as many potentially high-risk individuals as possible is often more important than achieving high overall accuracy alone.

---

## Objectives

* Perform data cleaning and preprocessing.
* Handle missing values and duplicate records.
* Analyze the distribution of the target variable.
* Explore relationships between health, demographic, and lifestyle factors.
* Encode categorical and ordinal features appropriately.
* Scale numerical features for machine learning.
* Train and compare multiple classification algorithms.
* Address class imbalance during model optimization.
* Perform hyperparameter tuning using `RandomizedSearchCV`.
* Evaluate the final model using multiple classification metrics.
* Analyze influential features using Logistic Regression coefficients.
* Deploy the final prediction model as an interactive Streamlit web application.
* Make the trained model accessible through Hugging Face Spaces.

---

## Dataset

The dataset contains demographic, health, and lifestyle-related information used to predict cardiovascular disease risk.

### Original Features

| Feature                        | Description                                       |
| ------------------------------ | ------------------------------------------------- |
| `General_Health`               | Self-reported general health condition            |
| `Checkup`                      | Time since the last health checkup                |
| `Exercise`                     | Whether the individual exercises                  |
| `Heart_Disease`                | Target variable indicating cardiovascular disease |
| `Skin_Cancer`                  | History of skin cancer                            |
| `Other_Cancer`                 | History of other cancer                           |
| `Depression`                   | History of depression                             |
| `Diabetes`                     | Diabetes status                                   |
| `Arthritis`                    | History of arthritis                              |
| `Sex`                          | Gender of the individual                          |
| `Age_Category`                 | Age group                                         |
| `Height_(cm)`                  | Height in centimeters                             |
| `Weight_(kg)`                  | Weight in kilograms                               |
| `BMI`                          | Body Mass Index                                   |
| `Smoking_History`              | Smoking history                                   |
| `Alcohol_Consumption`          | Alcohol consumption level                         |
| `Fruit_Consumption`            | Fruit consumption level                           |
| `Green_Vegetables_Consumption` | Green vegetable consumption level                 |
| `FriedPotato_Consumption`      | Fried potato consumption level                    |

---

## Data Preprocessing

The following preprocessing steps were performed:

### 1. Missing Value Handling

Missing values were identified and handled during the data preprocessing stage to ensure the dataset was suitable for machine learning.

### 2. Duplicate Removal

Duplicate records were identified and removed to reduce redundancy and improve data quality.

### 3. Categorical Encoding

Different encoding techniques were applied based on the nature of the variables.

* Binary categorical features were encoded numerically.
* Ordinal variables were mapped according to their natural order.
* Nominal categorical variables were transformed using One-Hot Encoding.

### 4. Feature Expansion

The original dataset contained **19 features**. After applying One-Hot Encoding to categorical variables, the processed dataset contained **24 features**.

### 5. Feature Scaling

`StandardScaler` was used to standardize numerical features before training the machine learning models.

### 6. Train-Test Split

The dataset was divided into training and testing subsets using an **80:20 split** with stratification to preserve the class distribution.

---

## Class Imbalance

The target variable showed significant class imbalance.

| Heart Disease |   Count |
| ------------- | ------: |
| No            | 283,883 |
| Yes           |  24,971 |

The minority class represented approximately **8%** of the dataset.

Because of this imbalance, accuracy alone was not considered sufficient for evaluating model performance.

The final Logistic Regression model used:

```text
class_weight = balanced
```

This helped the model give greater importance to the minority class and improve its ability to identify individuals with cardiovascular disease.

---

## Machine Learning Models

The following classification algorithms were trained and compared:

* Logistic Regression
* Decision Tree
* Random Forest
* K-Nearest Neighbors (KNN)
* XGBoost

The models were evaluated using:

* Accuracy
* Precision
* Recall
* F1-Score

The comparison showed that **Logistic Regression** provided the best overall performance for this project and was selected for further optimization.

---

## Hyperparameter Tuning

The selected Logistic Regression model was optimized using:

```text
RandomizedSearchCV
```

The best hyperparameters obtained were:

| Parameter      | Value      |
| -------------- | ---------- |
| Solver         | `saga`     |
| Penalty        | `l1`       |
| C              | `100`      |
| Class Weight   | `balanced` |
| Max Iterations | `200`      |

The tuning process focused on optimizing the **F1-Score**, which provides a balance between Precision and Recall and is particularly useful for imbalanced classification problems.

---

## Final Model Performance

The optimized Logistic Regression model was evaluated on the unseen test dataset.

| Metric    |      Score |
| --------- | ---------: |
| Accuracy  | **73.70%** |
| Precision | **20.83%** |
| Recall    | **80.40%** |
| F1-Score  | **33.08%** |
| ROC-AUC   |  **0.839** |

### Classification Report

| Class                | Precision | Recall | F1-Score |
| -------------------- | --------: | -----: | -------: |
| 0 – No Heart Disease |      0.98 |   0.73 |     0.84 |
| 1 – Heart Disease    |      0.21 |   0.80 |     0.33 |

The model achieved a **Recall of 80.40% for the positive class**, meaning it successfully identified a large proportion of individuals with cardiovascular disease in the test dataset.

The **ROC-AUC score of 0.839** indicates that the model has a strong ability to distinguish between individuals with and without cardiovascular disease.

---

## Feature Importance & Key Insights

Feature influence was analyzed using the coefficients of the Logistic Regression model.

The most influential features included:

| Feature               | Coefficient |
| --------------------- | ----------: |
| Age Category          |      1.0017 |
| General Health        |     -0.6172 |
| Sex                   |      0.4500 |
| Smoking History       |      0.2102 |
| Diabetes              |      0.1956 |
| Recent Health Checkup |      0.1874 |
| Arthritis             |      0.1445 |
| Depression            |      0.1241 |
| BMI                   |      0.0963 |
| Weight                |     -0.0945 |

### Key Findings

* **Age Category** was the strongest positive predictor, indicating a strong relationship between increasing age and cardiovascular disease risk.
* **General Health** was highly influential, with better self-reported health associated with lower predicted cardiovascular risk.
* **Sex** was an important predictive factor in the model.
* **Smoking History** showed a positive association with cardiovascular disease risk.
* **Diabetes** was an important predictor, highlighting the relationship between metabolic health and cardiovascular risk.
* **Arthritis and Depression** also contributed to the model's predictions.
* **BMI** showed a positive relationship with cardiovascular disease risk.
* Lifestyle-related factors such as exercise and dietary consumption were also included in the prediction system.

---

## Why Recall Matters

The dataset is highly imbalanced, with significantly fewer positive cardiovascular disease cases than negative cases.

In this context, a model with high accuracy can still fail to identify a substantial number of high-risk individuals.

Therefore, **Recall was treated as an important evaluation metric**.

The final model achieved:

> **80.40% Recall for the cardiovascular disease class**

This means the model was able to identify approximately 80% of the actual positive cases in the test dataset.

For an initial screening or risk assessment system, prioritizing recall can be valuable because missing a potentially high-risk individual may be more concerning than incorrectly flagging some low-risk individuals for further assessment.

---

## Deployment

The trained model was deployed as an interactive web application using:

* **Streamlit** – Web application framework
* **Hugging Face Spaces** – Cloud deployment platform
* **Joblib** – Model and scaler serialization

The deployed application allows users to enter health and lifestyle information and receive:

* Cardiovascular disease risk prediction
* Estimated prediction probability
* Easy-to-understand risk indication

### Deployment Architecture

```text
User Input
    ↓
Streamlit Web Application
    ↓
Data Preprocessing
    ↓
Categorical Encoding
    ↓
Feature Ordering
    ↓
Feature Scaling
    ↓
Trained Logistic Regression Model
    ↓
Prediction + Probability
    ↓
Risk Result
```

---

## Tech Stack

### Programming Language

* Python

### Data Analysis

* Pandas
* NumPy

### Data Visualization

* Matplotlib
* Seaborn

### Machine Learning

* Scikit-learn
* XGBoost

### Model Optimization

* RandomizedSearchCV

### Model Persistence

* Joblib

### Deployment

* Streamlit
* Hugging Face Spaces

---

## Project Structure

```text
Cardiovascular-Disease-Prediction/
│
├── app.py
├── cardiovascular_disease_model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
└── notebook/
    └── cardiovascular_disease_prediction.ipynb
```

---

## Run the Project Locally

### 1. Clone the Repository

```bash
git clone <your-github-repository-url>
```

### 2. Navigate to the Project Directory

```bash
cd Cardiovascular-Disease-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## Disclaimer

This project is intended for **educational, research, and demonstration purposes only**.

The predictions generated by this application should **not be considered a medical diagnosis or a substitute for professional medical advice**. Cardiovascular disease risk should always be assessed by qualified healthcare professionals using comprehensive clinical evaluation and appropriate medical tests.

---

## Future Improvements

Potential future improvements include:

* Testing advanced ensemble and deep learning architectures.
* Applying advanced class imbalance techniques such as SMOTE.
* Performing extensive feature selection and feature engineering.
* Optimizing the classification threshold based on healthcare-specific requirements.
* Improving precision while maintaining high recall.
* Adding explainable AI techniques such as SHAP for individual predictions.
* Adding interactive visualizations to the deployed application.
* Integrating additional clinical features for improved prediction performance.
* Implementing continuous monitoring and model retraining with new data.

---

## Conclusion

This project demonstrates a complete end-to-end machine learning workflow for cardiovascular disease risk prediction. From data preprocessing and exploratory analysis to multi-model comparison, hyperparameter tuning, model interpretation, and cloud deployment, the project follows a practical machine learning pipeline.

The final Logistic Regression model achieved a **ROC-AUC score of 0.839** and a **Recall of 80.40%** for the cardiovascular disease class. The results demonstrate the potential of machine learning as a supporting tool for identifying individuals who may require further cardiovascular risk assessment.

The deployed Streamlit application provides an accessible interface for interacting with the trained model and demonstrates how a machine learning model can be transformed into a practical end-user application.

---

## Author

**Sonu Saini**

B.Tech Computer Science (AI & Data Science)

---

⭐ If you found this project useful, consider giving the repository a star!
