import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

def load_data(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return None
    
    df = pd.read_csv(file_path)
    required_columns = ['team1','team2','toss_winner','toss_decision','winner','venue']
    df = df[required_columns].dropna()
    return df

def encode_toss_decision(df):
    df['toss_decision'] = df['toss_decision'].apply(lambda x: 1 if str(x).lower() == 'bat' else 0)
    return df

def encode_teams_venues(df):
    teams = pd.concat([df['team1'], df['team2'], df['toss_winner'], df['winner']]).unique()
    venues = df['venue'].unique()

    team_encoding = {team: idx for idx, team in enumerate(teams)}
    reverse_team_encoding = {idx: team for team, idx in team_encoding.items()}
    venue_encoding = {venue: idx for idx, venue in enumerate(venues)}
    reverse_venue_encoding = {idx: venue for venue, idx in venue_encoding.items()}

    df['team1'] = df['team1'].map(team_encoding)
    df['team2'] = df['team2'].map(team_encoding)
    df['toss_winner'] = df['toss_winner'].map(team_encoding)
    df['winner'] = df['winner'].map(team_encoding)
    df['venue'] = df['venue'].map(venue_encoding)

    return df, team_encoding, reverse_team_encoding, venue_encoding, reverse_venue_encoding

def train_and_save_model(df, encodings):
    X = pd.get_dummies(df[['team1','team2','toss_winner','toss_decision','venue']],
                       columns=['team1','team2','toss_winner','venue'])
    y = df['winner']
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    
    print(f"Training Accuracy: {accuracy_score(y, model.predict(X)) * 100:.2f}%")

    # Save everything needed for inference
    artifacts = {
        'model': model,
        'feature_columns': X.columns.tolist(),
        **encodings
    }
    joblib.dump(artifacts, 'model_artifacts.pkl')
    print("Model and encodings saved to 'model_artifacts.pkl'.")

if __name__ == "__main__":
    # Update the file path here to point to the new folder
    file_path = "training/Match_Info.csv"
    
    df = load_data(file_path)
    if df is not None:
        df = encode_toss_decision(df)
        df, team_enc, rev_team_enc, ven_enc, rev_ven_enc = encode_teams_venues(df)
        encodings = {
            'team_encoding': team_enc,
            'reverse_team_encoding': rev_team_enc,
            'venue_encoding': ven_enc,
            'reverse_venue_encoding': rev_ven_enc
        }
        train_and_save_model(df, encodings)
