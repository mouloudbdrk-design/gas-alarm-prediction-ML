from sklearn.model_selection import train_test_split
from src.metric import challenge_metric

def evaluate_model(model, X, y):

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_val)

    score = challenge_metric(y_val.values, preds)

    print("Validation score :", score)

    return score