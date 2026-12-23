# Cybercrime Trend Analysis and Prediction Using Machine Learning

**Course:** Data Science (`M23BCA503`) | **Semester:** V Semester – CSE (Artificial Intelligence) | **Academic Year:** 2026–2027  
**Institution:** Maharaja Institute of Technology Mysore (Department of Computer Science and Engineering — Artificial Intelligence)

## Team Members
- **Virat Tejas Gowda** (`4MH24CA059`)
- **Durga Prasad** (`4MH24CA015`)

## Problem Statement
Cybercrime in India is escalating rapidly across states, metropolitan cities, and crime categories. This project applies the end-to-end Data Science process to clean multi-segment reported cybercrime data, analyze statistical distributions and regional trends, engineer leakage-free longitudinal features, and train machine learning models to forecast next-period cybercrime volumes, classify high-risk jurisdictions, and cluster state cybercrime profiles.

## Dataset Information
- **Dataset Name:** Dataset CyberCrime in India (`01_Dataset/raw_dataset.csv`)
- **Tathyakosh Source URL:** https://www.tathyakosh.in/datasets/LAW-8620
- **Original Kaggle URL:** https://www.kaggle.com/datasets/seanangelonathanael/dataset-cybercrime-in-india
- **License / Domain:** MIT License | Law & Justice
- **Description:** `191` raw rows and `17` columns capturing reported cybercrime cases across Indian Metropolitan Cities, States, and Union Territories across 15 cybercrime motives (`Fraud`, `Extortion`, `Sexual Exploitation`, `Personal Revenge`, `Causing Disrepute`, `Anger`, `Prank`, `Others`, etc.) and `Total`.

## Project Directory Structure
```text
DS02/
├── 01_Dataset/
│   ├── raw_dataset.csv
│   ├── cleaned_dataset.csv
│   └── dataset_source.txt
├── 02_Jupyter_Notebooks/
│   ├── 01_Problem_Definition_and_Data_Collection.ipynb
│   ├── 02_Data_Preparation.ipynb
│   ├── 03_Statistical_Analysis.ipynb
│   ├── 04_Exploratory_Data_Analysis.ipynb
│   ├── 05_Feature_Engineering_and_Selection.ipynb
│   ├── 06_Machine_Learning.ipynb
│   ├── 07_Model_Evaluation.ipynb
│   └── 08_Interpretation_and_Conclusion.ipynb
├── 03_Source_Code/
│   ├── data_preprocessing.py
│   ├── visualization.py
│   └── model_training.py
├── 04_Visualizations/
│   ├── histograms.png
│   ├── boxplots.png
│   ├── scatterplots.png
│   ├── correlation_heatmap.png
│   ├── national_trend_and_motives.png
│   ├── top_states_and_cities.png
│   ├── statistical_summary_trends.png
│   ├── feature_engineering_summary.png
│   ├── ml_model_comparison_and_elbow.png
│   ├── regression_evaluation.png
│   └── classification_clustering_evaluation.png
├── 05_Model_Results/
│   ├── evaluation_metrics.csv
│   └── model_results.txt
├── 06_Project_Report/
├── 07_Presentation/
├── README.md
└── requirements.txt
```

## How to Run the Project
1. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Run the modular Python pipeline from the project root (`DS02/`):
   ```powershell
   python 03_Source_Code/data_preprocessing.py
   python 03_Source_Code/visualization.py
   python 03_Source_Code/model_training.py
   ```
3. Open and run the notebooks in order inside `02_Jupyter_Notebooks/`:
   ```powershell
   jupyter notebook 02_Jupyter_Notebooks/
   ```
