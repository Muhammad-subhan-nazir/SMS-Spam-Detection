import os
import re

import joblib
import streamlit as st

projectFolder = os.path.dirname(os.path.abspath(__file__))
modelFile = os.path.join(projectFolder, "models", "best-model.pkl")

st.set_page_config(page_title="SMS Spam Detection System", page_icon="📩", layout="centered")


@st.cache_resource
def loadModel():
    return joblib.load(modelFile)


def cleanText(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clearMessage():
    st.session_state["message"] = ""
    st.session_state["result"] = None


if "result" not in st.session_state:
    st.session_state["result"] = None

model = loadModel()
modelName = type(model.named_steps["classifier"]).__name__

st.title("SMS Spam Detection System")
st.write("Type or paste an SMS message below and press **Predict** to check whether it is **SPAM** or **HAM** (a normal message).")
st.caption(f"Model: TF-IDF + {modelName}, trained on the UCI SMS Spam Collection dataset.")

message = st.text_area("SMS message", key="message", height=150, placeholder="Example: Congratulations! You have won a free prize. Call now to claim.")

leftColumn, rightColumn = st.columns(2)
predictClicked = leftColumn.button("Predict", type="primary")
rightColumn.button("Clear", on_click=clearMessage)

if predictClicked:
    if message.strip() == "":
        st.session_state["result"] = None
        st.warning("Please enter an SMS message before pressing Predict.")
    elif cleanText(message) == "":
        st.session_state["result"] = None
        st.warning("The message has no letters or numbers to analyse. Please enter a real SMS message.")
    else:
        cleaned = cleanText(message)
        prediction = model.predict([cleaned])[0]
        confidence = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([cleaned])[0]
            confidence = probabilities[list(model.classes_).index(prediction)] * 100
        st.session_state["result"] = {"prediction": prediction, "confidence": confidence}

result = st.session_state["result"]
if result is not None:
    if result["prediction"] == "spam":
        st.error("Prediction: **SPAM**. This message looks like unwanted or promotional spam.")
    else:
        st.success("Prediction: **HAM**. This message looks like a normal message.")
    if result["confidence"] is not None:
        st.metric("Confidence", f"{result['confidence']:.1f}%")
    else:
        st.info(f"Confidence score: not available. {modelName} does not produce probabilities, so the app shows only the predicted label.")

st.divider()
st.caption("M. SUBHAN NAZIR (FA24-BSE-146) · ML Semester Project · COMSATS University Islamabad, Lahore Campus")
