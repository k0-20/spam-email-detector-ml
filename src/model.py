import pandas as pd
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Get correct path to dataset
base_path = os.path.dirname(os.path.dirname(__file__))
data_path = os.path.join(base_path, "data", "spam.csv")

data = pd.read_csv(data_path)
# Separate message and label
X = data["message"]
y = data["label"]

# Convert text to numbers
vectorizer = CountVectorizer()
X_vector = vectorizer.fit_transform(X)

# Train model
model = MultinomialNB()
model.fit(X_vector, y)


# Ask user for message
user_message = input("Enter a message to check: ")

# Convert message to vector
message_vector = vectorizer.transform([user_message])

prediction = model.predict(message_vector)

print("Prediction:", prediction[0])