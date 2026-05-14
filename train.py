import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import pickle

# Load dataset
df = pd.read_csv("car.csv")

# Columns
cols = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]

encoders = {}
for col in cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# X and y
X = df[cols]
y = df["class"]

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

# Save encoders
pickle.dump(encoders, open("encoders.pkl", "wb"))