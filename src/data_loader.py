import pandas as pd

def load_data():

    x_train = pd.read_csv("x_train.csv")
    y_train = pd.read_csv("y_train.csv")
    x_test = pd.read_csv("x_test.csv")

    X = x_train.drop(columns=["ID"])
    y = y_train.drop(columns=["ID"])

    test_ids = x_test["ID"].copy()
    X_test = x_test.drop(columns=["ID"])

    return X, y, X_test, test_ids