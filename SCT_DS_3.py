import pandas as pd

# Load dataset (semicolon-separated)
df = pd.read_csv(r"bank-additional-full.csv", sep=";")

print(df.head())
print(df.info())

print(df.isnull().sum())

# Convert 'yes'/'no' to 1/0 in target
df["y"] = df["y"].map({"yes": 1, "no": 0})

# One-hot encode categorical features
df = pd.get_dummies(df, drop_first=True)


from sklearn.model_selection import train_test_split

X = df.drop("y", axis=1)
y = df["y"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


from sklearn.tree import DecisionTreeClassifier

# Create and train
clf = DecisionTreeClassifier(max_depth=5, random_state=42)
clf.fit(X_train, y_train)


from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

from sklearn import tree
import matplotlib.pyplot as plt

plt.figure(figsize=(20,10))
tree.plot_tree(clf, filled=True, feature_names=X.columns, class_names=["No","Yes"], rounded=True)
plt.show()


import numpy as np

importance = pd.Series(clf.feature_importances_, index=X.columns)
print(importance.sort_values(ascending=False).head(10))
