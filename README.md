# World Cup Scoreline Predictor

A machine learning project that predicts football match scorelines using Elo ratings and historical match data.

## Overview

This project builds a simple scoreline prediction pipeline for football matches.  
It trains two separate models:
- one model to predict home team goals,
- one model to predict away team goals.

The project also includes an Elo-based lookup system used to retrieve the latest rating for each team before a given year.

The current version is designed as a learning and portfolio project, with a first working pipeline focused on World Cup-style match prediction.

## Objectives

The main goals of this project are:
- build a reusable machine learning pipeline for football score prediction,
- practice feature engineering and modular project structure,
- use Elo ratings as predictive input features,
- create a project that can later be extended to other football competitions.

## Technologies

This project currently uses:
- Python
- Pandas
- Scikit-learn
- Jupyter Notebook
- Elo-based feature engineering

## Project structure

```bash
World-Cup-Scoreline-Predictor/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── features/
│   ├── models/
│   └── ...
├── README.md
├── requirements.txt
└── .gitignore
```
## Workflow
The project workflow is the following:
	1.	Load and prepare the processed dataset.
	2.	Build the Elo reference table.
	3.	Create features and targets.
	4.	Train one model for home goals.
	5.	Train one model for away goals.
	6.	Predict a match score from two team names and a given year.
## Data
The project uses historical football match data stored locally in the repository.
Main processed dataset used by the pipeline:
	
•	 data/processed/final_df.csv 

## How to run the project
1. Clone the repository
```bash
git clone <your-repository-url>
cd World-Cup-Scoreline-Predictor
```

2. Install dependencies
```bash
pip install -r requirements.txt
```
3. Launch the notebook
Open Jupyter Notebook or Jupyter Lab, then run the notebook from the  notebooks/  folder.

**Example usage**

Example prediction call:
```bash
prediction = predict_match("Spain", "Argentina", elo_ref, year=2026)
print_prediction(prediction)
```

## Current status
This version provides a working end-to-end pipeline:
	
    •	data loading,	
    •	feature engineering,
	•	Elo lookup,
	•	model training,
	•	score prediction.

The current goal is not perfect exact score prediction, but a functional baseline that can be improved later.

## Limitations
Current limitations include:
	
    •	exact score prediction remains difficult,
	•	the number of predictive variables is still limited,
	•	the project can be improved with richer football context and more features,
	•	the current version is still an early-stage portfolio project.

## Future improvements
Planned next steps:
	
    •	add more predictive features,
	•	improve model tuning and evaluation,
	•	test the project on other football competitions,
	•	make the pipeline more robust and reusable,
	•	continue improving prediction quality over time.
## Author
Created by Amin Kaabi

**Credits** :
- Kaggle dataset for elo rating : https://www.kaggle.com/datasets/afonsofernandescruz/2026-fifa-world-cup-historical-elo-ratings
- The upstream source: **World Football Elo Ratings** (eloratings.net), maintained by Kirill Bukin and Erik Gebhardt continuing the work of Bob Runyan and the late Andrew Wallechinsky.
