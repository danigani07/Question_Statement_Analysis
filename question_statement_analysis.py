import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Load dataset
df = pd.read_csv("dataset.csv")

# Convert labels to numbers (question = 1, statement = 0)
df["label"] = df["label"].map({"question": 1, "statement": 0})

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(df["sentence"], df["label"], test_size=0.2, random_state=42)

# Convert text to numbers
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Train the model using Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions on test data
y_pred = model.predict(X_test)

# Calculate performance metrics
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
