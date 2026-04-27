import streamlit as st
from datasets import load_dataset
from collections import Counter
import matplotlib.pyplot as plt
import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="AraModernBERT Project", layout="wide")

# -------------------------
# STYLE (DARK MODE)
# -------------------------
st.markdown("""
<style>
.stApp {background: #0f172a; color: #e5e7eb;}
.card {background:#111827; padding:20px; border-radius:15px; margin-bottom:20px;}
</style>
""", unsafe_allow_html=True)

# -------------------------
# LOAD DATA
# -------------------------
@st.cache_data
def load_data():
    return load_dataset("arbml/SANAD", split="train")

dataset = load_data()

# detect column
text_column = "Article" if "Article" in dataset.column_names else dataset.column_names[0]
labels = dataset["label"]
label_names = dataset.features["label"].names

# -------------------------
# PREPROCESSING
# -------------------------
def clean(text):
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

# -------------------------
# TITLE
# -------------------------
st.title("🌙 AraModernBERT Long Document Classification")

# -------------------------
# DATA EXPLORATION
# -------------------------
st.subheader("Dataset Info")

c1, c2 = st.columns(2)
c1.metric("Samples", len(dataset))
c2.metric("Classes", len(label_names))

# -------------------------
# SAMPLE
# -------------------------
st.subheader("Example")

idx = st.slider("Choose index", 0, len(dataset)-1, 0)
sample = dataset[idx]

st.write(sample[text_column][:500])
st.write("Label:", label_names[sample["label"]])

# -------------------------
# VISUALIZATION
# -------------------------
st.subheader("Class Distribution")

counts = Counter(labels)
names = [label_names[i] for i in counts.keys()]
vals = list(counts.values())

fig, ax = plt.subplots()
ax.bar(names, vals)
plt.xticks(rotation=40)
st.pyplot(fig)

# -------------------------
# LENGTH ANALYSIS
# -------------------------
st.subheader("Document Length")

texts = dataset[text_column][:3000]
lengths = [len(t.split()) for t in texts]

st.metric("Average Length", int(sum(lengths)/len(lengths)))

fig2, ax2 = plt.subplots()
ax2.hist(lengths, bins=40)
st.pyplot(fig2)

# -------------------------
# IMBALANCE
# -------------------------
st.subheader("Imbalance Analysis")

maj = max(vals)
minv = min(vals)
st.write("Imbalance Ratio:", round(maj/minv, 2))

# -------------------------
# BASELINE MODEL
# -------------------------
st.subheader("Baseline Model (TF-IDF + Logistic Regression)")

if st.button("Run Baseline"):
    sample_per_class = 300

    balanced_texts = []
    balanced_labels = []

    for label_id in sorted(set(dataset["label"])):
        class_data = dataset.filter(lambda x: x["label"] == label_id)
        class_sample = class_data.select(range(min(sample_per_class, len(class_data))))

        balanced_texts.extend(class_sample[text_column])
        balanced_labels.extend(class_sample["label"])

    balanced_texts = [clean(str(t)) for t in balanced_texts]

    vec = TfidfVectorizer(max_features=5000)
    X = vec.fit_transform(balanced_texts)

    model = LogisticRegression(max_iter=500)
    model.fit(X, balanced_labels)

    acc = model.score(X, balanced_labels)

    st.success(f"Baseline model trained successfully!")
    st.write("Number of training samples:", len(balanced_texts))
    st.write("Number of classes:", len(set(balanced_labels)))
    st.write(f"Baseline Training Accuracy: {acc:.2f}")

# -------------------------
# ARAMODERNBERT
# -------------------------
st.subheader("AraModernBERT Model")

@st.cache_resource
def load_model():
    name = "NAMAA-Space/AraModernBert-Base-V1.0"
    tok = AutoTokenizer.from_pretrained(name)
    mod = AutoModelForSequenceClassification.from_pretrained(name, num_labels=7)
    return tok, mod

if st.button("Load AraModernBERT"):
    tok, mod = load_model()
    st.success("Model Loaded")

    text = clean(sample[text_column])

    inp512 = tok(text, return_tensors="pt", max_length=512, truncation=True)
    inp8192 = tok(text, return_tensors="pt", max_length=8192, truncation=True)

    st.write("512 tokens:", inp512["input_ids"].shape)
    st.write("8192 tokens:", inp8192["input_ids"].shape)

# -------------------------
# PIPELINE
# -------------------------
st.subheader("Pipeline")

st.code("""
Dataset → Cleaning → TF-IDF / AraModernBERT
→ Classification → Evaluation
""")

# -------------------------
# STATUS
# -------------------------
st.subheader("Status")

st.success("✔ Data Exploration")
st.success("✔ Preprocessing")
st.success("✔ Visualization")
st.success("✔ Imbalance Handling")
st.success("✔ Baseline Model")
st.success("✔ AraModernBERT Integration")