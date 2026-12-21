# Planetary Defense Analytics

## Project Overview

Planetary Defense Analytics is a Machine Learning project focused on analyzing asteroids using their physical and orbital characteristics. The project aims to identify potentially hazardous asteroids, predict asteroid diameters, and discover natural patterns among asteroid populations using Machine Learning techniques.

By applying classification, regression, and clustering algorithms, this project explores how Machine Learning can support asteroid analysis and planetary defense research.

## Problem Statement

Thousands of asteroids are continuously discovered and monitored by space agencies. Analyzing every asteroid manually is challenging due to the large volume of astronomical data.

This project uses Machine Learning techniques to analyze asteroid characteristics, identify potentially hazardous asteroids, estimate their diameters, and group them based on their similarities.

## Project Objectives

- Identify Potentially Hazardous Asteroids (PHAs).
- Predict asteroid diameters using available features.
- Group asteroids based on their orbital and physical characteristics.
- Explore patterns and relationships within asteroid data.
- Develop an interactive web application for asteroid analysis.

## Project Cases

### Case 1: Classification – PHA Prediction

This case focuses on predicting whether an asteroid is a Potentially Hazardous Asteroid (PHA) or Non-Potentially Hazardous Asteroid.

- Target variable: `pha`
- Explored and analyzed asteroid features.
- Handled class imbalance in the dataset.
- Applied feature selection techniques.
- Built and compared classification models.
- Used SHAP for model explainability.

### Case 2: Regression – Asteroid Diameter Prediction

This case focuses on predicting the diameter of an asteroid using its physical and orbital properties.

- Target variable: `diameter`
- Performed exploratory data analysis.
- Selected relevant features for prediction.
- Applied feature scaling where required.
- Built and compared regression models.
- Evaluated model predictions.
- Used SHAP to understand feature contributions.

### Case 3: Clustering – Asteroid Grouping

This case focuses on grouping asteroids based on their orbital and physical characteristics without using predefined hazard labels.

- Selected relevant features such as semi-major axis (`a`), eccentricity (`e`), inclination (`i`), and albedo.
- Applied StandardScaler for feature scaling.
- Used the Elbow Method to explore the number of clusters.
- Compared different cluster counts using Silhouette Scores.
- Applied K-Means clustering.
- Analyzed cluster distributions and characteristics.

## Streamlit Application

An interactive Streamlit application was developed to bring the three Machine Learning cases together in a single interface.

The application allows users to:

- Predict whether an asteroid is potentially hazardous.
- Estimate an asteroid's diameter.
- Identify the cluster to which an asteroid belongs.
- Explore model predictions and SHAP-based explanations.

**Live Application:** [(https://planetarydefenseanalytics-yjknhtdz2ev2gw5ejd58wm.streamlit.app/)]

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Class Imbalance Handling:** SMOTE
- **Model Explainability:** SHAP
- **Model Saving:** Pickle
- **Web Application:** Streamlit
- **Version Control:** Git and GitHub


## How to Run the Project

1. Clone the repository:

```bash
git clone <your-github-repository-url>
```

2. Navigate to the project folder:

```bash
cd Planetary-Defense-Analytics
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

5. Open the local URL provided in the terminal to access the application.

## Conclusion

Planetary Defense Analytics demonstrates how Machine Learning can be applied to astronomical data through classification, regression, and clustering. The project combines data analysis, predictive modeling, unsupervised learning, and explainable AI in an interactive Streamlit application to support asteroid analysis and planetary defense research.
