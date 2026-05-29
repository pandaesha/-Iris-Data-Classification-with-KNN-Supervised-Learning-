import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score
import matplotlib.pyplot as plt

# 1. Load data
iris = datasets.load_iris()
X, y = iris.data, iris.target
print("Features shape:", X.shape)
print("Labels shape:", y.shape)
print("Feature names:", iris.feature_names)
print("Class labels:", iris.target_names)

# 2. Shuffle & Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y, shuffle=True
)
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

# 3. Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train KNN (start with K=5)
k = 5
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train_scaled, y_train)

# 5. Predict
y_pred = knn.predict(X_test_scaled)

# 6. Evaluation
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))
print("Weighted F1 Score:", f1_score(y_test, y_pred, average='weighted'))
print("Accuracy:", accuracy_score(y_test, y_pred))

# 7. Elbow method - Find best K
errors = []
f1s = []
possible_ks = list(range(1, 16))
for k_ in possible_ks:
    model = KNeighborsClassifier(n_neighbors=k_)
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
    error = np.mean(pred != y_test)
    errors.append(error)
    f1s.append(f1_score(y_test, pred, average="weighted"))

plt.figure(figsize=(8,4))
plt.plot(possible_ks, errors, marker='o')
plt.xlabel('K Value')
plt.ylabel('Test Error Rate')
plt.title('Error Rate vs. K')
plt.grid(True)
plt.show()

plt.figure(figsize=(8,4))
plt.plot(possible_ks, f1s, marker='s', c='orange')
plt.xlabel('K Value')
plt.ylabel('Weighted F1 Score')
plt.title('F1 Score vs. K')
plt.grid(True)
plt.show()

best_k = possible_ks[np.argmax(f1s)]
print("Best K (highest F1):", best_k)