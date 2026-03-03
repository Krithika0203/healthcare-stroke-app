import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("datasets/healthcare-dataset-stroke-data.csv")

df.drop("id", axis=1, inplace=True)

# Handle missing values
df["bmi"].fillna(df["bmi"].mean(), inplace=True)

# Encode categorical columns
le = LabelEncoder()

categorical_cols = [
    "gender", "ever_married", "work_type",
    "Residence_type", "smoking_status"
]

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

X = df.drop("stroke", axis=1)
y = df["stroke"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(class_weight="balanced")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

pickle.dump(model, open("models/stroke_model.pkl", "wb"))

print("Model saved successfully!")