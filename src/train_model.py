from sklearn.ensemble import RandomForestRegressor

def train_final_model(X, y):

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_split=0.01,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X, y)

    return model