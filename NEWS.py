import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import nltk
nltk.download('stopwords')

import joblib 

from nltk.corpus import stopwords

from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score

from sklearn.metrics import classification_report

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

from sklearn.naive_bayes import MultinomialNB

from sklearn.svm import LinearSVC

#LOADING THE DATASETS

a= pd.read_csv("Fake.csv", low_memory = False )
b= pd.read_csv("True.csv")

#INSPECTING THE DATASETS
print(f'The shape of the data Fake is {a.shape}')
print(f'The shape of data True is {b.shape}')
print("The info of the datafiles a displayed below ")
print(a.info())
print("The info of the datafiles b displayed below ")
print(b.info())
print("The description of the data file a dsplayed below")
print(a.describe())
print("The description of the datafiles b displayed below ")
print(b.describe())

print("The first five rows of the datafiles a displayed below ")

print(a.head())

print("The first five rows of datafile b displayed below ")
print(b.head())

print("The total number of null values in datafile a :")
print(a.isnull().sum())
print("The total number of null values in datafile b :")
print(b.isnull().sum())
print("The total number of duplicated values in datafile a :")
print(a.duplicated().sum())
print("The total number of duplicated values in datafile b :")
print(b.duplicated().sum())
print("The total number of empty trails in datafile a :")
print((a["text"].str.strip()=="").sum())
print("The total number of empty trails in datafile b :")
print((b["text"].str.strip()=="").sum())

#DATAQUALITYRESULTS

print("Showing the empty strings:")
print(a[a["text"].str.strip()==""].head())
print(b[b["text"].str.strip()==""].head())
print("Removing the empty strings")
a.drop(a[a["text"].str.strip()==""].index,inplace = True)
b.drop(b[b["text"].str.strip()==""].index ,inplace = True)
print("Displaying the numbers of rows and columns of datafile a: ")
print(a.shape)
print("Displaying the numbers of rows and columns of datafile b: ")
print(b.shape)
print("Showing the duplicates values of datafile a :")
print(a[a.duplicated()].head())
print("Showing the duplicates values of datafile b :")
print(b[b.duplicated()].head())
print("Removing the duplicated values of datafile a and b")
a.drop_duplicates(inplace=True)
b.drop_duplicates(inplace=True)
print("Displaying the  number of rows and columns of datafile a:")
print(a.shape)
print("Displaying the  number of rows and columns of datafile b :")
print(b.shape)

print("Labelling the Datasets")
a["label"]= 0
b["label"]= 1
print("Displaying the rows of dataset a after labelling it as 0")
print(a.head())

print("Displaying the rows of dataset b after labelling it as 1")
print(b.head())
print("Combining the datasets")
data = pd.concat([a,b],ignore_index = True)
print("Displaying numbers of rows and columns after combining both the datasets")
print(data.shape)
print("Displaying the first five rows :")
print(data.head())
print("Displaying the last five rows :")
print(data.tail())
print("The number of times each label occurs:")
print(data["label"].value_counts())
print("Displaying the proportinons of each label occuring")
print(data["label"].value_counts(normalize=True)*100)

#bargraph
data["label"].value_counts().plot(kind="bar")
plt.title("Distribution of Fake and Real News")
plt.xlabel("News Label")
plt.ylabel("Number of Articles")
plt.xticks([0,1],["Fake","Real"], rotation=0)
plt.show()

print("Displaying how many time each subject appears:")
print(data["subject"].value_counts())
print("Dissplaying label wise subject distribution: ")
print(pd.crosstab(data["subject"], data["label"]))



#Visualizing subject distribution
subject_data = pd.crosstab(data["subject"], data["label"])

subject_data.plot(kind="bar", figsize=(12, 6))
plt.title("Subject Distribution: Fake vs Real News")
plt.xlabel("Subject")
plt.ylabel("Number of Articles")
plt.xticks(rotation=45)
plt.legend(["Fake", "Real"])
plt.tight_layout()
plt.show()

#text length analysis
data["text_length"] = data["text"].apply(len)
print("Displaying average length of article for each label:")
print(data.groupby("label")["text_length"].mean())



data.boxplot(column="text_length", by="label")
plt.title("Article Length: Fake vs Real")
plt.xlabel("News Label (0 = Fake, 1 = Real)")
plt.ylabel("Number of Characters")
plt.suptitle("")
plt.show()




data["content"] = data["title"] + " " + data["text"]
print("First 5 rows displyed after combining title and text")
print(data[["title", "text", "content"]].head())


data["content"] = data["content"].str.lower()
print("First 5 rows displayed after converting the content to lowercase")
print(data["content"].head())



data["content"] = data["content"].str.replace(
    r'https?://\S+|www\.\S+',
    '',
    regex=True
)

data["content"] = data["content"].str.replace(
    r'<.*?>',
    '',
    regex=True
)
print("Displayed five rows after removing urls and html tags:")
print(data["content"].head())

#tokenization
data["tokens"] = data["content"].apply(lambda x: x.split())
print("Displaying the dataset after breaking into tokens:")
print(data[["content", "tokens"]].head())



stop_words = set(stopwords.words('english'))
stop_words = stop_words - {'not', 'no', 'never'}
data["tokens_clean"] = data["tokens"].apply(
    lambda words: [word for word in words if word not in stop_words]
)
print("Displaying after preserving important negative words:")

print(data[["tokens", "tokens_clean"]].head())

#stemming
ps = PorterStemmer()
data["stemmed"] = data["tokens_clean"].apply(
    lambda words: [ps.stem(word) for word in words]
)
print(data[["tokens_clean", "stemmed"]].head())

print("Displaying the clean_text: ")
data["clean_text"] = data["tokens_clean"].apply(lambda x: " ".join(x))


#vectorization
tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(data["clean_text"])
print("Displaying the dimensions of TF-IDF matrix")
print(X.shape)



X_train_text, X_test_text, y_train, y_test = train_test_split(
    data["clean_text"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"]
)

print("Training samples:", len(X_train_text))
print("Testing samples:", len(X_test_text))


tfidf = TfidfVectorizer(max_features=5000)

X_train = tfidf.fit_transform(X_train_text)

X_test = tfidf.transform(X_test_text)

print("Training matrix:", X_train.shape)
print("Testing matrix:", X_test.shape)




lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)
print("Logistic Regression training completed!")


y_pred_lr = lr_model.predict(X_test)

print("First 10 predictions:", y_pred_lr[:10])
print("First 10 actual labels:", y_test.iloc[:10].values)

accuracy_lr = accuracy_score(y_test, y_pred_lr)

print("Logistic Regression Accuracy:", accuracy_lr * 100, "%")


print(classification_report(
    y_test,
    y_pred_lr,
    target_names=["Fake News", "Real News"]
))

cm = confusion_matrix(y_test, y_pred_lr)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Fake News", "Real News"]
)

display.plot()
plt.title("Logistic Regression - Confusion Matrix")
plt.show()


nb_model = MultinomialNB()

nb_model.fit(X_train, y_train)

print("Naive Bayes training completed!")

y_pred_nb = nb_model.predict(X_test)

print("First 10 predictions:", y_pred_nb[:10])
print("First 10 actual labels:", y_test.iloc[:10].values)

accuracy_nb = accuracy_score(y_test, y_pred_nb)

print("Naive Bayes Accuracy:", accuracy_nb * 100, "%")

print(classification_report(
    y_test,
    y_pred_nb,
    target_names=["Fake News", "Real News"]
))

svm_model = LinearSVC(max_iter=2000)

svm_model.fit(X_train, y_train)

print("Linear SVM training completed!")

y_pred_svm = svm_model.predict(X_test)

print("First 10 predictions:", y_pred_svm[:10])
print("First 10 actual labels:", y_test.iloc[:10].values)

accuracy_svm = accuracy_score(y_test, y_pred_svm)

print("Linear SVM Accuracy:", accuracy_svm * 100, "%")

print(classification_report(
    y_test,
    y_pred_svm,
    target_names=["Fake News", "Real News"]
))



models = [
    "Logistic Regression",
    "Naive Bayes",
    "Linear SVM"
]

accuracies = [
    accuracy_lr * 100,
    accuracy_nb * 100,
    accuracy_svm * 100
]

plt.figure(figsize=(9, 5))
plt.bar(models, accuracies)

plt.title("Accuracy Comparison of ML Algorithms")
plt.xlabel("Algorithms")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

for i, value in enumerate(accuracies):
    plt.text(i, value + 0.2, f"{value:.2f}%", ha="center")

plt.show()




joblib.dump(svm_model, "fake_news_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")


for i in range(5):
    article = X_test_text.iloc[i]
    actual = y_test.iloc[i]
    predicted = svm_model.predict(X_test[i])[0]

    print("\nArticle:", article[:300])
    print("Actual label:", actual)
    print("Predicted label:", predicted)