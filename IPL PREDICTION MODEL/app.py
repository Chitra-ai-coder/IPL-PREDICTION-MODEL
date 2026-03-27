from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the saved model and encodings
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
    raise FileNotFoundError("model_artifacts.pkl not found. Please make sure your training script finished running successfully.")

@app.route('/')
def home():
    # Pass the teams and venues to the frontend to populate the dropdown menus
    return render_template('index.html', teams=reverse_team_encoding, venues=reverse_venue_encoding)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    team1 = data['team1']
    team2 = data['team2']
    toss_winner = data['toss_winner']
    toss_decision = data['toss_decision']
    venue = data['venue']

    # 1. Prepare input using the loaded encodings
    input_dict = {
        'team1': team_encoding[team1],
        'team2': team_encoding[team2],
        'toss_winner': team_encoding[toss_winner],
        'toss_decision': 1 if toss_decision.lower() == 'bat' else 0,
        'venue': venue_encoding[venue]
    }

    # 2. One-hot encode the input just like we did in training
    input_df = pd.get_dummies(pd.DataFrame([input_dict]), columns=['team1', 'team2', 'toss_winner', 'venue'])

    # 3. Add any missing columns that the model expects (fill with 0)
    missing_cols = [c for c in feature_columns if c not in input_df.columns]
    if missing_cols:
        zeros = pd.DataFrame(0, index=input_df.index, columns=missing_cols)
        input_df = pd.concat([input_df, zeros], axis=1)

    # 4. Reorder columns to match the exact order the model was trained on
    input_df = input_df[feature_columns]

    # 5. Make the prediction
    pred_class = model.predict(input_df)[0]
    pred_winner = reverse_team_encoding[pred_class]
    prob = model.predict_proba(input_df)[0]

    # 6. Format the response
    response = {
        "predicted_winner": pred_winner,
        "team1": team1,
        "team2": team2,
        "prob_team1": round(prob[team_encoding[team1]] * 100, 2),
        "prob_team2": round(prob[team_encoding[team2]] * 100, 2)
    }
    
    return jsonify(response)

if __name__ == "__main__":
    # Run the Flask app on port 5000
    app.run(debug=True)