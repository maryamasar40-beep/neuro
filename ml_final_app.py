import numpy as np
from sklearn.naive_bayes import GaussianNB

# Training dataset (مثال مختلف شوية)
features = np.array([
    [22, 60],
    [29, 68],
    [31, 85],
    [40, 78]
])

labels = np.array([1, 1, 0, 0])

# Create and train the model
model = GaussianNB()
model.fit(features, labels)

# New sample for prediction
sample = np.array([[26, 70]])

# Perform prediction
predicted_class = model.predict(sample)
class_probabilities = model.predict_proba(sample)

print("Predicted Class:", predicted_class[0])
print("Class Probabilities:", class_probabilities)