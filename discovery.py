import time
import pandas as pd
from pycaret.classification import setup, compare_models, plot_model, pull

# Load and clean
df = pd.read_csv("data/bank-additional.csv", sep=";")
df = df.drop(columns=["duration"])

# ---------- PyCaret workflow ----------
start = time.time()

setup(data=df, target="y", session_id=42)
top3 = compare_models(n_select=3)
best = top3[0]

print(pull())
plot_model(best, plot="confusion_matrix", save=True)

print(f"PyCaret time: {time.time() - start:.1f} seconds")
print("Best model:", best)

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

# ---------- scikit-learn workflow ----------
start = time.time()

X = df.drop(columns=["y"])
y = df["y"]

num_cols = X.select_dtypes(include="number").columns
cat_cols = X.select_dtypes(exclude="number").columns

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
categorical = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", numeric, num_cols),
    ("cat", categorical, cat_cols),
])

model = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])

model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))

joblib.dump(model, "model.joblib")
print(f"sklearn time: {time.time() - start:.1f} seconds")

print(df.groupby("month")["y"].apply(lambda s: (s == "yes").mean()).round(3))