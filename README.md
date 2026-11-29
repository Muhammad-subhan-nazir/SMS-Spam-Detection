# SMS Spam Detection System using Machine Learning

| | |
|---|---|
| **Student** | M. SUBHAN NAZIR |
| **Roll Number** | FA24-BSE-146 |
| **Subject** | ML |
| **Instructor** | Dr. Rao Muhammad Adeel Nawab |
| **Department** | Department of Computer Science |
| **University** | COMSATS University Islamabad, Lahore Campus |

A complete, beginner-friendly machine learning project that reads an SMS message and predicts whether it is **SPAM** or **HAM** (a normal message). It uses **TF-IDF** features and compares **six traditional machine learning algorithms**. The best model is saved and used in a **Streamlit** web application that can be deployed on **Streamlit Community Cloud**.

---

## 1. Results at a glance (actual results)

Dataset after cleaning: 5,169 messages. 80:20 stratified split: 4,135 training and 1,034 testing messages (903 ham, 131 spam). Model selection used **10-fold cross-validation on the training set**; the test set was used once for the final scores.

| Model | CV Spam F1 (10-fold) | Test Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---|---|---|---|---|
| **Linear SVM (selected)** | **0.9336** | **0.9787** | 0.9739 | 0.8550 | **0.9106** |
| Random Forest | 0.8954 | 0.9807 | 1.0000 | 0.8473 | 0.9174 |
| Multinomial Naive Bayes | 0.8942 | 0.9739 | 0.9906 | 0.8015 | 0.8861 |
| K-Nearest Neighbors | 0.8641 | 0.9642 | 1.0000 | 0.7176 | 0.8356 |
| Logistic Regression | 0.8234 | 0.9613 | 0.9789 | 0.7099 | 0.8230 |
| Decision Tree | 0.8119 | 0.9652 | 0.8926 | 0.8244 | 0.8571 |

**Best model: Linear SVM.** It had clearly the highest cross-validated spam F1-score (0.9336 vs 0.8954 for the runner-up). On the test set it caught 112 of 131 spam messages and wrongly flagged only 3 of 903 normal messages. Random Forest scored slightly higher on this one test set, but lower in cross-validation, and it missed short obvious spam messages in our own examples (see section 11).

---

## 2. Project structure

```
SMS-Spam-Detection/
├── data/
│   └── SMSSpamCollection             UCI dataset (5,574 messages, tab-separated)
├── notebooks/
│   └── SMS-Spam-Detection.ipynb      complete notebook (already executed, works in Google Colab)
├── models/
│   └── best-model.pkl                saved pipeline: TF-IDF + Linear SVM
├── graphs/                           class distribution, comparisons, 6 confusion matrices
├── app.py                            Streamlit web application
├── trainmodel.py                     same training as the notebook, as one script
├── requirements.txt                  Python packages
├── README.md                         this file
├── Project-Report.pdf                project report
├── SMS-Spam-Detection-Presentation.pptx   3-slide presentation (editable)
└── SMS-Spam-Detection-Presentation.pdf    the same presentation as PDF
```

---

## 3. How the project works (beginner explanation)

1. **Data.** The UCI SMS Spam Collection has 5,574 real SMS messages, each marked *ham* or *spam*. Only about 13% are spam, so the data is **imbalanced**.
2. **Cleaning.** Duplicate messages (403) are removed so the same message cannot be in both the training and testing sets. Every message is lowercased, symbols are replaced by spaces (numbers are kept, because phone numbers and prices are typical of spam) and extra spaces are removed.
3. **Split.** 80% of the messages are used for training and 20% for testing. *Stratified* means both parts have the same spam percentage. `random_state=42` makes the results repeatable.
4. **TF-IDF.** Computers need numbers, so each message becomes a vector of 3,000 numbers. Each number is the TF-IDF weight of a word or word pair: high when the word is frequent in this message but rare in other messages (like "prize", "claim", "txt"). The vectorizer learns its vocabulary from the **training messages only** (it is inside a scikit-learn `Pipeline`), so no information from the test set leaks into training.
5. **Six algorithms.** Logistic Regression, Linear SVM, Decision Tree, Random Forest, Multinomial Naive Bayes and K-Nearest Neighbors (with cosine distance, which suits sparse TF-IDF vectors) are each trained on the same features.
6. **Choosing the best.** Accuracy is misleading here (a model that always says "ham" gets about 87%), so we use the **F1-score of the spam class**, averaged over **10-fold cross-validation** on the training set.
7. **Final test.** Every model is tested once on the 1,034 unseen test messages: accuracy, precision, recall, F1, classification report and confusion matrix.
8. **Saving.** The whole pipeline (TF-IDF + Linear SVM) is saved to `models/best-model.pkl` with `joblib`.
9. **Web app.** `app.py` loads that file once (no retraining), cleans the user's message with the same `cleanText` function and shows SPAM or HAM.
10. **Confidence.** A linear SVM gives a distance from its boundary, not a probability, so the app honestly says that a confidence score is not available for this model. If a model with `predict_proba` (for example Random Forest) is saved instead, the app automatically shows its probability.

---

## 4. Running the project on Windows 11

### Step 1: Install Python
Download Python 3.12 (or 3.11-3.13) from https://www.python.org/downloads/ and tick **"Add python.exe to PATH"** during installation.

### Step 2: Open PowerShell in the project folder
Unzip the project, open the `SMS-Spam-Detection` folder in File Explorer, click the address bar, type `powershell` and press Enter. Check Python:

```powershell
python --version
```

(If `python` is not found, use `py` instead in all commands.)

### Step 3: Create a virtual environment and install the packages

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell says *running scripts is disabled*, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### Step 4 (optional): Retrain the models
The trained model is already included. To repeat the whole experiment (about 30 seconds):

```powershell
python trainmodel.py
```

It prints the dataset statistics, the classification report and confusion matrix of all six models, the comparison table, the best model, and tests the saved model. It also re-creates all graphs.

### Step 5: Run the web application

```powershell
streamlit run app.py
```

Your browser opens at http://localhost:8501. Type a message, press **Predict**. Press **Clear** to empty the box. Stop the app with **Ctrl+C** in PowerShell.

### Step 6 (optional): Open the notebook on Windows

```powershell
pip install notebook
jupyter notebook notebooks/SMS-Spam-Detection.ipynb
```

---

## 5. Running the notebook in Google Colab

1. Go to https://colab.research.google.com and sign in with a Google account.
2. **File → Upload notebook** and choose `notebooks/SMS-Spam-Detection.ipynb` from the project.
3. **Runtime → Run all.**
4. The notebook downloads the dataset automatically from the UCI website (the first code cell under "Dataset Download and Loading"). If the download is blocked, click the folder icon on the left, create a folder `data` and upload the `SMSSpamCollection` file from the project's `data` folder into it, then run the notebook again.
5. All libraries it uses (pandas, scikit-learn, matplotlib, joblib) are already installed in Colab, so no installation is needed.
6. The trained model is saved to `models/best-model.pkl` and the graphs to `graphs/` inside Colab's file panel. Colab files are deleted when the session ends; right-click a file and choose **Download** to keep it.

Note: Colab may have a different scikit-learn version. For deployment, use the `best-model.pkl` that comes with this project (trained with scikit-learn 1.9.1, matching `requirements.txt`). If you deploy a model trained in Colab, change the `scikit-learn==` line in `requirements.txt` to Colab's version (`import sklearn; print(sklearn.__version__)`).

---

## 6. Deploying on Streamlit Community Cloud

The app has **not** been deployed yet: deployment needs your own GitHub and Streamlit accounts. Follow these steps (about 10 minutes):

1. **Create a GitHub account** at https://github.com (if you do not have one).
2. **Create a new public repository**, for example `sms-spam-detection` (click **New** on GitHub). Do not add a README there.
3. **Upload the project files.** On the new repository page click **uploading an existing file**, then drag in the *contents* of the `SMS-Spam-Detection` folder: `app.py`, `requirements.txt`, `trainmodel.py`, `README.md` and the folders `models`, `data`, `graphs`, `notebooks` (dragging folders keeps their structure). Click **Commit changes**. The important files for the app are `app.py`, `requirements.txt` and `models/best-model.pkl`; they must be in the same positions as in this project.
4. Go to https://share.streamlit.io and **sign in with GitHub** (allow access when asked).
5. Click **Create app** → **Deploy a public app from GitHub** (wording may change slightly).
6. Fill in:
   - **Repository:** `your-username/sms-spam-detection`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** choose a name, e.g. `subhan-sms-spam`
7. Open **Advanced settings** and choose **Python 3.12**. Click **Save**.
8. Click **Deploy**. The first build installs the packages and takes a few minutes. When it finishes, your app is online at `https://<your-app-name>.streamlit.app`.
9. Test it with a spam and a ham message and copy the link into your report or presentation.

If the build fails, open **Manage app → Logs**. The most common causes are a wrong main file path, a missing `models/best-model.pkl`, or a Python version without a matching scikit-learn (choose Python 3.12).

---

## 7. Dataset and licence

- **UCI SMS Spam Collection**: https://archive.ics.uci.edu/dataset/228/sms
- T. A. Almeida, J. M. Gómez Hidalgo and A. Yamakami, "Contributions to the Study of SMS Spam Filtering: New Collection and Results", *Proceedings of the 2011 ACM Symposium on Document Engineering (DocEng'11)*, 2011.
- Licence: Creative Commons Attribution 4.0 (CC BY 4.0), which allows redistribution with attribution, so the file is included in `data/`. If it is missing, `trainmodel.py` and the notebook download it automatically from UCI.
- The file must be read with `quoting=csv.QUOTE_NONE`; otherwise pandas treats quotation marks inside messages as special and loses 2 messages (5,572 instead of 5,574).

---

## 8. Key settings

| Item | Setting |
|---|---|
| Cleaning | lowercase, replace non-letters/non-digits with spaces, remove extra spaces, drop duplicates |
| TF-IDF | `stop_words="english"`, `ngram_range=(1, 2)`, `max_features=3000`, `lowercase=True` |
| Split | 80:20, stratified, `random_state=42` |
| Model selection | 10-fold stratified cross-validation, spam F1-score |
| Logistic Regression | `max_iter=1000` |
| Linear SVM | `LinearSVC` default settings |
| Decision Tree | default settings |
| Random Forest | `n_estimators=200` |
| Naive Bayes | `MultinomialNB` default settings |
| KNN | `n_neighbors=5`, `metric="cosine"` |

---

## 9. What was tested (and what was not)

Executed and verified in the development environment (Linux, Python 3.13, scikit-learn 1.9.1):
- The dataset loads with all 5,574 messages (4,827 ham, 747 spam), no missing values, 403 duplicate rows.
- All six models train, are evaluated and produce graphs (`python trainmodel.py`).
- The notebook was executed from top to bottom; all outputs inside it are real.
- The best model is selected automatically from the computed results; the saved file loads again and predicts new messages (6 of 6 examples correct).
- The app logic in `app.py` was run with a small stand-in for the Streamlit library: empty input → warning, input without letters/digits → warning, spam text → SPAM, normal text → HAM, Clear → empty box.
- The presentation has exactly 3 slides (checked by reading the file and rendering it to PDF).

Not tested here (environment limitations):
- **The real Streamlit app was not started**, because installing the `streamlit` package was blocked in this environment. Run `streamlit run app.py` (section 4) to check it.
- **Not run on Windows or in Google Colab.** The code uses `os.path.join` for every path and only libraries that Colab already includes.
- **The UCI download link was not reachable from the development environment.** The same UCI file was taken from a public GitHub copy and verified (5,574 lines, 4,827 ham / 747 spam, identical format). The automatic download code was therefore not executed here.
- **Not deployed** to Streamlit Community Cloud (needs your accounts, section 6).

---

## 10. Viva preparation: likely questions with simple answers

1. **What problem does your project solve?**
   It automatically classifies an SMS as spam (unwanted/promotional/fraud) or ham (normal), so spam can be filtered.
2. **Why is this a text classification problem with unstructured data?**
   The input is free text, not a table of numbers, so we first have to extract numeric features from it.
3. **Which dataset did you use and how big is it?**
   The UCI SMS Spam Collection: 5,574 messages, 4,827 ham and 747 spam. After removing 403 duplicates and 2 empty messages, 5,169 remained.
4. **Why did you remove duplicates?**
   If the same message is in both training and testing data, the model is tested on something it has already seen, which makes results look better than they are (data leakage).
5. **What is TF-IDF?**
   Term Frequency × Inverse Document Frequency. A word gets a high weight if it appears often in a message but rarely in other messages, so informative words like "prize" count more than common words like "you".
6. **What TF-IDF settings did you use and why?**
   English stop words removed, single words and word pairs (1-2 grams) because phrases like "call now" are strong spam signals, and the 3,000 most frequent terms to keep the model small.
7. **How did you prevent data leakage?**
   The TF-IDF vectorizer and the classifier are in one scikit-learn Pipeline, so the vectorizer is fitted only on training data (also inside each cross-validation fold). Duplicates were removed before splitting.
8. **Why an 80:20 stratified split?**
   80% gives enough data to learn, 20% (1,034 messages) is enough to test. Stratified keeps about 12.6% spam in both sets, so the test set represents the real data.
9. **What is 10-fold cross-validation and why did you use it?**
   The training data is split into 10 parts; the model is trained 10 times, each time tested on a different part. The average is more reliable than one split, and it lets us choose the model without using the test set.
10. **Why is accuracy not enough here?**
    Only about 13% of messages are spam. A model that always predicts ham gets about 87% accuracy but catches no spam. Precision, recall and F1 for the spam class show the real quality.
11. **Explain precision and recall for spam.**
    Precision: of the messages flagged as spam, how many really were spam (high precision = few real messages blocked). Recall: of all spam messages, how many were caught (high recall = little spam gets through).
12. **What is the F1-score?**
    The harmonic mean of precision and recall; it is high only when both are high.
13. **Which model was best and what were its results?**
    Linear SVM: cross-validated spam F1 0.9336; on the test set accuracy 97.87%, spam precision 97.39%, spam recall 85.50%, spam F1 0.9106.
14. **Random Forest had higher test accuracy. Why didn't you choose it?**
    Its advantage was only on one test set (0.9174 vs 0.9106 F1, a difference of about one message), but its 10-fold cross-validation F1 was clearly lower (0.8954 vs 0.9336), and it missed short obvious spam messages in our own examples. Choosing by cross-validation is more reliable.
15. **Explain the confusion matrix of your best model.**
    Of 903 ham messages, 900 were correct and 3 wrongly marked spam. Of 131 spam messages, 112 were caught and 19 were missed.
16. **Why does KNN use cosine distance?**
    TF-IDF vectors are long and sparse; cosine similarity compares which words two messages share regardless of message length, which works better than plain Euclidean distance for text.
17. **Why does Naive Bayes work well for text?**
    It uses the probability of each word appearing in spam vs ham messages; it is very fast and suits word-count style features.
18. **Why does your app not show a confidence percentage?**
    Linear SVM does not output probabilities, only a distance from its decision boundary. Showing that as a percentage would be misleading, so the app shows only the label. With a probabilistic model (e.g. Random Forest) the app shows the probability automatically.
19. **How is the model used in the web app without retraining?**
    The trained pipeline is saved once with `joblib.dump` to `best-model.pkl`; the app loads it with `joblib.load` (cached by `st.cache_resource`) and only calls `predict`.
20. **Why must the app clean text the same way as training?**
    The model learned from cleaned text; different preprocessing would create different features and wrong predictions.
21. **How do you deploy it to the cloud?**
    Put the project on GitHub and connect the repository to Streamlit Community Cloud, with `app.py` as the main file; Streamlit installs `requirements.txt` and runs the app.
22. **Why is scikit-learn pinned to version 1.9.1 in requirements.txt?**
    A model saved with one scikit-learn version should be loaded with the same version; otherwise it may give warnings or errors.
23. **What are the limitations?**
    The dataset is from 2011 and small; new spam types (links, delivery or crypto scams, Roman Urdu messages) may be missed. Some spam is still missed (recall 85.5%).
24. **How could you improve it?**
    Hyperparameter tuning (e.g. the SVM's C value), class weights for the spam class, newer and larger datasets, and transformer models such as BERT.
25. **Why not use deep learning or transformers?**
    The task and dataset are small; traditional models already reach about 98% accuracy, train in seconds and are easy to explain and deploy.

---

## 11. Example predictions of the saved model

| Message | Prediction |
|---|---|
| Congratulations! You have won a free iPhone. Call 09061701461 now to claim your prize | SPAM |
| Hey, are we still meeting for lunch tomorrow at 1? | HAM |
| URGENT! Your mobile number has been awarded a 2000 cash prize. Text CLAIM to 81010 | SPAM |
| Can you send me the notes from today's lecture please | HAM |
| You have been selected for a FREE holiday. Reply YES to 80082 to book now | SPAM |
| I will be late, the bus is stuck in traffic | HAM |
| Free entry to win cash prizes, text WIN to 87121 now | SPAM |

(The Random Forest model predicted HAM for the "FREE holiday" and "Free entry" messages, which is one reason the cross-validation-based choice of Linear SVM is preferred.)
