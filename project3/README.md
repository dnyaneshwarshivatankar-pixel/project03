# Patient Segmentation System

A Flask web application that groups patient records into three segments by age, visit frequency and consultation cost using K-Means clustering.

> **Disclaimer:** This is a demonstration using synthetic data. Clusters are not medical diagnoses or treatment recommendations. Do not enter real patient information.

## Features

- User registration, login and logout with password hashing
- Add, view, update, delete, search and filter patient records
- K-Means clustering with feature scaling
- Cluster statistics and characteristics
- Dashboard and scatter plots using Chart.js
- Keyword-based help chatbot

## Tech Stack

- **Backend:** Python, Flask
- **Database:** SQLite
- **Machine learning:** scikit-learn
- **Frontend:** HTML, CSS, Bootstrap, Chart.js

## Project Structure

```
├── app.py
├── db.sqlite
├── README.md
├── assets/
│   ├── chatbot.png
│   ├── dashboard.png
│   └── patient segmentation.png
└── templates/
    ├── index.html
    ├── login.html
    ├── register.html
    ├── dashboard.html
    ├── add_patient.html
    ├── view_patients.html
    ├── segmentation.html
    ├── chatbot.html
    └── about.html
```

## Installation

1. Open a terminal in the project folder.
2. Install the dependencies:
   ```bash
   pip install flask scikit-learn
   ```
3. Start the application:
   ```bash
   python app.py
   ```
4. Open `http://127.0.0.1:5000` and register an account.

An internet connection is needed to load Bootstrap and Chart.js.

## How Clustering Works

1. Age, visit frequency and consultation cost are read from the database.
2. `StandardScaler` puts the three features on a comparable scale.
3. K-Means divides the records into 3 clusters.
4. Clusters are numbered from lowest to highest average consultation cost.

Clustering needs at least 3 records with different values.

## Screenshots

### Dashboard

![Dashboard](assets/dashboard.png)

### Patient Segmentation

![Patient Segmentation](assets/patient%20segmentation.png)

### Chatbot

![Chatbot](assets/chatbot.png)
