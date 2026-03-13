def create_features(X):

    X = X.copy()

    group1 = ["M4", "M5", "M6", "M7"]
    group2 = ["M12", "M13", "M14", "M15"]

    # Features groupe 1
    X["M4_7_mean"] = X[group1].mean(axis=1)
    X["M4_7_min"] = X[group1].min(axis=1)
    X["M4_7_max"] = X[group1].max(axis=1)
    X["M4_7_amp"] = X["M4_7_max"] - X["M4_7_min"]

    # Features groupe 2
    X["M12_15_mean"] = X[group2].mean(axis=1)
    X["M12_15_min"] = X[group2].min(axis=1)
    X["M12_15_max"] = X[group2].max(axis=1)
    X["M12_15_amp"] = X["M12_15_max"] - X["M12_15_min"]

    # Différences locales
    X["M5_minus_M4"] = X["M5"] - X["M4"]
    X["M6_minus_M5"] = X["M6"] - X["M5"]
    X["M7_minus_M6"] = X["M7"] - X["M6"]

    X["M13_minus_M12"] = X["M13"] - X["M12"]
    X["M14_minus_M13"] = X["M14"] - X["M13"]
    X["M15_minus_M14"] = X["M15"] - X["M14"]

    # Interactions humidité
    caps = ["M4","M5","M6","M7","M12","M13","M14","M15"]

    for c in caps:
        X[f"{c}_x_Humidity"] = X[c] * X["Humidity"]

    return X