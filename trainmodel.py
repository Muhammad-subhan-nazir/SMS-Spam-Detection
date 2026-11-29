import csv
import io
import os
import re
import urllib.request
import zipfile

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, make_scorer, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

projectFolder = os.path.dirname(os.path.abspath(__file__))
dataFile = os.path.join(projectFolder, "data", "SMSSpamCollection")
modelFile = os.path.join(projectFolder, "models", "best-model.pkl")
graphsFolder = os.path.join(projectFolder, "graphs")
datasetUrl = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
randomState = 42

shortNames = {
    "Logistic Regression": "logistic-regression",
    "Linear SVM": "svm",
    "Decision Tree": "decision-tree",
    "Random Forest": "random-forest",
    "Multinomial Naive Bayes": "naive-bayes",
    "K-Nearest Neighbors": "knn",
}


def downloadDataset():
    print("Dataset not found, downloading it from the UCI Machine Learning Repository...")
    os.makedirs(os.path.dirname(dataFile), exist_ok=True)
    response = urllib.request.urlopen(datasetUrl, timeout=60)
    archive = zipfile.ZipFile(io.BytesIO(response.read()))
    with open(dataFile, "wb") as outputFile:
        outputFile.write(archive.read("SMSSpamCollection"))
    print("Dataset saved to", dataFile)


def loadDataset():
    if not os.path.exists(dataFile):
        downloadDataset()
    return pd.read_csv(dataFile, sep="\t", header=None, names=["label", "message"], quoting=csv.QUOTE_NONE, encoding="utf-8")


def cleanText(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def makeModels():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=randomState),
        "Linear SVM": LinearSVC(random_state=randomState),
        "Decision Tree": DecisionTreeClassifier(random_state=randomState),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=randomState),
        "Multinomial Naive Bayes": MultinomialNB(),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
    }


def makePipeline(classifier):
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=3000)
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def plotClassDistribution(data):
    counts = data["label"].value_counts()
    plt.figure(figsize=(6, 4))
    bars = plt.bar(counts.index, counts.values, color=["#1f4e9b", "#e04f5f"])
    plt.bar_label(bars)
    plt.title("Class Distribution (after removing duplicates)")
    plt.xlabel("Class")
    plt.ylabel("Number of messages")
    plt.tight_layout()
    plt.savefig(os.path.join(graphsFolder, "class-distribution.png"), dpi=150)
    plt.close()


def plotAccuracy(results):
    plt.figure(figsize=(9, 5))
    bars = plt.bar(results["Model"], results["Accuracy"], color="#1f4e9b")
    plt.bar_label(bars, labels=[f"{value:.4f}" for value in results["Accuracy"]])
    plt.ylim(0.85, 1.0)
    plt.title("Accuracy Comparison of Six Models (test set)")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(graphsFolder, "accuracy-comparison.png"), dpi=150)
    plt.close()


def plotMetrics(results):
    metricNames = ["Spam Precision", "Spam Recall", "Spam F1"]
    colors = ["#1f4e9b", "#5b9bd5", "#e04f5f"]
    positions = range(len(results))
    width = 0.25
    plt.figure(figsize=(11, 5.5))
    for number, metric in enumerate(metricNames):
        shifted = [position + (number - 1) * width for position in positions]
        plt.bar(shifted, results[metric], width, label=metric, color=colors[number])
    plt.xticks(list(positions), results["Model"], rotation=20, ha="right")
    plt.ylim(0, 1.15)
    plt.ylabel("Score")
    plt.title("Spam-Class Precision, Recall and F1-Score of Six Models (test set)")
    plt.legend(loc="upper center", ncol=3)
    plt.tight_layout()
    plt.savefig(os.path.join(graphsFolder, "metrics-comparison.png"), dpi=150)
    plt.close()


def plotConfusionMatrix(name, testLabels, predictions):
    matrix = confusion_matrix(testLabels, predictions, labels=["ham", "spam"])
    display = ConfusionMatrixDisplay(matrix, display_labels=["Ham", "Spam"])
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(graphsFolder, f"confusion-matrix-{shortNames[name]}.png"), dpi=150)
    plt.close()


def main():
    os.makedirs(graphsFolder, exist_ok=True)
    os.makedirs(os.path.dirname(modelFile), exist_ok=True)

    data = loadDataset()
    print("Dataset size:", data.shape)
    print("Messages per class:", data["label"].value_counts().to_dict())
    print("Missing values:", int(data.isnull().sum().sum()))
    print("Duplicate rows:", int(data.duplicated().sum()))

    data = data.dropna().drop_duplicates().reset_index(drop=True)
    data["message"] = data["message"].apply(cleanText)
    data = data[data["message"] != ""].reset_index(drop=True)
    print("Size after removing duplicates and empty messages:", data.shape)
    print("Messages per class after cleaning:", data["label"].value_counts().to_dict())
    plotClassDistribution(data)

    trainText, testText, trainLabels, testLabels = train_test_split(
        data["message"], data["label"], test_size=0.2, stratify=data["label"], random_state=randomState)
    print("Training messages:", len(trainText), " Testing messages:", len(testText))

    folds = StratifiedKFold(n_splits=10, shuffle=True, random_state=randomState)
    spamF1Scorer = make_scorer(f1_score, pos_label="spam")
    rows = []
    trainedPipelines = {}
    for name, classifier in makeModels().items():
        pipeline = makePipeline(classifier)
        crossScores = cross_val_score(pipeline, trainText, trainLabels, cv=folds, scoring=spamF1Scorer)
        pipeline.fit(trainText, trainLabels)
        predictions = pipeline.predict(testText)
        trainedPipelines[name] = pipeline
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(testLabels, predictions),
            "Spam Precision": precision_score(testLabels, predictions, pos_label="spam"),
            "Spam Recall": recall_score(testLabels, predictions, pos_label="spam"),
            "Spam F1": f1_score(testLabels, predictions, pos_label="spam"),
            "Macro F1": f1_score(testLabels, predictions, average="macro"),
            "CV Spam F1": crossScores.mean(),
        })
        print()
        print("=" * 60)
        print(name)
        print(classification_report(testLabels, predictions, digits=4))
        print("Confusion matrix [rows = actual ham, spam; columns = predicted ham, spam]:")
        print(confusion_matrix(testLabels, predictions, labels=["ham", "spam"]))
        plotConfusionMatrix(name, testLabels, predictions)

    results = pd.DataFrame(rows)
    plotAccuracy(results)
    plotMetrics(results)

    ranking = results.sort_values(["CV Spam F1", "Spam F1"], ascending=False).reset_index(drop=True)
    print()
    print("Model comparison (sorted by 10-fold cross-validation spam F1-score on the training set):")
    print(ranking.round(4).to_string(index=False))

    bestName = ranking.loc[0, "Model"]
    bestPipeline = trainedPipelines[bestName]
    joblib.dump(bestPipeline, modelFile)
    print()
    print("Best model:", bestName)
    print("Saved to", modelFile)

    loadedModel = joblib.load(modelFile)
    examples = [
        "Congratulations! You have won a free iPhone. Call 09061701461 now to claim your prize",
        "Hey, are we still meeting for lunch tomorrow at 1?",
        "Free entry to win cash prizes, text WIN to 87121 now",
        "URGENT! Your mobile number has been awarded a 2000 cash prize. Text CLAIM to 81010",
        "Can you send me the notes from today's lecture please",
    ]
    print()
    print("Testing the saved model on new messages:")
    for message in examples:
        prediction = loadedModel.predict([cleanText(message)])[0]
        print(f"  {prediction.upper():4} <- {message}")


if __name__ == "__main__":
    main()
