<div align="center">

# 🏏 IPL Predictor AI

**A premium, machine learning-powered web application that projects Indian Premier League (IPL) match winners.**

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Web_Framework-black.svg?style=for-the-badge&logo=flask)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-Machine_Learning-orange.svg?style=for-the-badge&logo=scikit-learn)](https://scikit-learn.org/)
[![HTML/CSS/JS](https://img.shields.io/badge/Frontend-Glassmorphism-brightgreen.svg?style=for-the-badge&logo=html5)](#)

</div>

---

## ✨ Features

* **🤖 Machine Learning Engine**: Powered by a Logistic Regression model trained on deep historical IPL match data.
* **🎬 Cinematic UI**: Features a scroll-linked animation that smoothly unblurs the background and transitions the landing page into the prediction dashboard.
* **🔍 Smart Dropdowns**: Custom-built, searchable comboboxes allow users to quickly type and filter teams and venues.
* **⚡ Dynamic Logic**: The "Toss Winner" options automatically update in real-time to only show the two teams selected for the match.
* **📊 Animated Data Visualization**: Win probabilities are displayed using smoothly animated, color-coded progress bars inside a premium modal popup.
* **💎 Premium Aesthetic**: Built with modern "Glassmorphism" principles—frosted glass panels, soft glows, and a professional sports-broadcast UI design.

---

## 🛠️ Tech Stack

### Backend & Machine Learning
* **Python** (Core logic)
* **Flask** (Web Server & API routing)
* **Scikit-Learn** (Logistic Regression classifier)
* **Pandas & NumPy** (Data cleaning & manipulation)
* **Joblib** (Model serialization)

### Frontend
* **HTML5 & CSS3** (Custom keyframe animations, Grid/Flexbox, UI styling)
* **Vanilla JavaScript** (DOM manipulation, Fetch API, Scroll event listeners, Combobox logic)

---

## 📁 Project Structure

```text
IPL-PREDICTION-MODEL/
│
├── static/                     
│   └── cricket.png             # High-res background image for the UI
│
├── templates/                  
│   └── index.html              # The frontend cinematic HTML interface
│
├── training/                   # Machine Learning directory
│   ├── Match_Info.csv          # Historical IPL dataset
│   └── train.py                # Script to train and save the ML model
│
├── app.py                      # Flask web server entry point
├── model_artifacts.pkl         # Auto-generated in root after running train.py
│
└── README.md                   # Project documentation
```

---

## 🚀 Installation & Setup

Follow these steps to run the application locally on your machine.

### 1. Prerequisites
Ensure you have Python installed. Setting up a virtual environment is highly recommended.

### 2. Install Dependencies
Open your terminal, navigate to the root project folder, and install the required Python libraries:

```bash
pip install pandas scikit-learn flask joblib
```

### 3. Train the Model
Before starting the web server, you must train the machine learning model so it can generate the `model_artifacts.pkl` artifact file. Run the training script from the root directory:

```bash
python training/train.py
```
Wait for the terminal to print the training accuracy. A new `model_artifacts.pkl` file will automatically appear in your main folder.

### 4. Start the Application
Once the model is trained, start the Flask web server:

```bash
python app.py
```

### 5. Launch
Open your web browser and navigate to:

```text
[http://127.0.0.1:5000/](http://127.0.0.1:5000/)
```
Scroll down to reveal the dashboard, enter your match parameters, and hit **Analyze Match**!

---

## 🧠 How the AI Works

* **Data Loading**: `train.py` parses historical match data from the CSV, extracting key variables like participating teams, the venue, and toss decisions.
* **Encoding**: Categorical text data (like team names and stadiums) are mapped to integers and one-hot encoded so the mathematical model can process them.
* **Training**: A Logistic Regression classifier identifies historical patterns, calculating the weight of different conditions that lead to a specific team's victory.
* **Inference**: When a user submits data via the frontend, `app.py` formats it to match the exact training structure, predicts the binary outcome, and calculates precise win probability percentages for both teams.

---

<div align="center"> 
  <p>Built with ❤️ for Cricket and Data Science.</p> 
</div>
