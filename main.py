import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
#import data
data=pd.read_csv("spam_dataset.csv")
print(data.head())
#convert text into numbers
vectorizer = CountVectorizer()
vectorizer = CountVectorizer(stop_words='english')
X= vectorizer.fit_transform (data["message"])
print(X.toarray()) 
from sklearn. model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
#FOR LABELING
y=data["label"]
X_train, X_test, y_train, y_test= train_test_split(X, y, test_size=0.2)
#train model
model = MultinomialNB()
model.fit(X_train,y_train)
#test model
accuracy= model.score(X_test,y_test)
print("Accuracy:",accuracy)

print("\n--- Spam Classifier ---")
print("Type 'exit' to stop\n")

# Loop to take user input
while True:
    message = input("Enter a message: ")

    if message.lower() == "exit":
        print("Exiting...")
        break
    
    # Convert input
    message_vector = vectorizer.transform([message])

    # Predict
    prediction = model.predict(message_vector)

    print("Prediction:", prediction[0])
    print()


