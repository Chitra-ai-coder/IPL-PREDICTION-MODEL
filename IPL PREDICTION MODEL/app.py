from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load artifacts from the root directory
model_path = 'model_artifacts.pkl'

if os.path.exists(model_path):
    artifacts = joblib.load(model_path)
    model = artifacts['model']
    feature_columns = artifacts['feature_columns']
    team_encoding = artifacts['team_encoding']
    reverse_team_encoding = artifacts['reverse_team_encoding']
    venue_encoding = artifacts['venue_encoding']
    reverse_venue_encoding = artifacts['reverse_venue_encoding']
else:
    raise FileNotFoundError("model_artifacts.pkl not found. Please run training/train.py first.")

@app.route('/')
def home():
    # Pass the teams and venues to the frontend
    return render_template('index.html', teams=reverse_team_encoding, venues=reverse_venue_encoding)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    team1 = data['team1']
    team2 = data['team2']
    toss_winner = data['toss_winner']
    toss_decision = data['toss_decision']
    venue = data['venue']

    # 1. Prepare input
    input_dict = {
        'team1': team_encoding[team1],
        'team2': team_encoding[team2],
        'toss_winner': team_encoding[toss_winner],
        'toss_decision': 1 if toss_decision.lower() == 'bat' else 0,
        'venue': venue_encoding[venue]
    }

    # 2. One-hot encode the input
    input_df = pd.get_dummies(pd.DataFrame([input_dict]), columns=['team1', 'team2', 'toss_winner', 'venue'])

    # 3. Fill missing columns with 0
    missing_cols = [c for c in feature_columns if c not in input_df.columns]
    if missing_cols:
        zeros = pd.DataFrame(0, index=input_df.index, columns=missing_cols)
        input_df = pd.concat([input_df, zeros], axis=1)

    input_df = input_df[feature_columns]

    # 4. Predict Probabilities
    prob = model.predict_proba(input_df)[0]
    
    # Extract the raw probabilities for just the two playing teams
    raw_prob_team1 = prob[team_encoding[team1]]
    raw_prob_team2 = prob[team_encoding[team2]]
    
    # Normalize the probabilities so they strictly sum to 100%
    total_raw_prob = raw_prob_team1 + raw_prob_team2
    
    if total_raw_prob > 0:
        normalized_prob_t1 = (raw_prob_team1 / total_raw_prob) * 100
        normalized_prob_t2 = (raw_prob_team2 / total_raw_prob) * 100
    else:
        # Fallback just in case
        normalized_prob_t1 = 50.0
        normalized_prob_t2 = 50.0

    # Determine the head-to-head winner
    if normalized_prob_t1 > normalized_prob_t2:
        pred_winner = team1
    else:
        pred_winner = team2

    response = {
        "predicted_winner": pred_winner,
        "team1": team1,
        "team2": team2,
        "prob_team1": round(normalized_prob_t1, 2),
        "prob_team2": round(normalized_prob_t2, 2)
    }
    
    return jsonify(response)

if __name__ == "__main__":
    app.run(debug=True)
