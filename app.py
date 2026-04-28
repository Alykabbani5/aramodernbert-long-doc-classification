import streamlit as st
from datasets import load_dataset
from collections import Counter
import matplotlib.pyplot as plt
import re
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="AraModernBERT Project",
    page_icon="🌙",
    layout="wide"
)

# =========================
# DARK STYLE
# =========================
st.markdown("""
<style>
.stApp {
    background: #0f172a;
    color: #e5e7eb;
}
.block-container {
    padding-top: 2rem;
}
.card {
    background: #111827;
    padding: 22px;
    border-radius: 18px;
    box-shadow: 0px 0px 0px 1px rgba(255,255,255,0.05),
                0px 10px 25px rgba(0,0,0,0.6);
    margin-bottom: 20px;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #f9fafb;
}
.subtitle {
    color: #94a3b8;
    font-size: 18px;
    margin-bottom: 25px;
}
.section-title {
    font-size: 25px;
    font-weight: 700;
    color: #f3f4f6;
    margin-bottom: 10px;
}
p, span, div {
    color: #d1d5db !important;
}
.stButton>button {
    background: linear-gradient(135deg, #2563eb, #1d4ed8);
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 18px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# =========================
# TITLE
# =========================
st.markdown(
    '<div class="main-title">🌙 AraModernBERT Long Document Classification</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">All charts, analysis, and training now depend on the selected sample size.</div>',
    unsafe_allow_html=True
)

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    return load_dataset("arbml/SANAD", split="train")

@st.cache_resource
def load_aramodernbert():
    model_name = "NAMAA-Space/AraModernBert-Base-V1.0"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=7
    )
    return tokenizer, model

def clean_arabic(text):
    text = re.sub(r"[إأآا]", "ا", str(text))
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ؤ", "ء", text)
    text = re.sub(r"ئ", "ء", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"[ًٌٍَُِّْ]", "", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^\u0600-\u06FF\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

with st.spinner("Loading SANAD dataset..."):
    dataset = load_data()

text_column = "Article" if "Article" in dataset.column_names else dataset.column_names[0]
label_column = "label"
label_names = dataset.features[label_column].names
num_classes = len(label_names)

# =========================
# SAMPLE SETTINGS
# =========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">⚙️ Sample Settings</div>', unsafe_allow_html=True)

sample_mode = st.radio(
    "Choose sampling mode",
    ["Balanced samples per class", "First N samples"],
    horizontal=True
)

if sample_mode == "Balanced samples per class":
    samples_per_class = st.slider(
        "Samples per class",
        min_value=50,
        max_value=2000,
        value=300,
        step=50
    )

    selected_indices = []

    for label_id in range(num_classes):
        class_indices = [
            i for i, label in enumerate(dataset[label_column])
            if label == label_id
        ]

        selected_indices.extend(class_indices[:min(samples_per_class, len(class_indices))])

    selected_dataset = dataset.select(selected_indices)

else:
    total_samples = st.slider(
        "Total samples",
        min_value=500,
        max_value=min(30000, len(dataset)),
        value=5000,
        step=500
    )

    selected_dataset = dataset.select(range(total_samples))

selected_texts = selected_dataset[text_column]
selected_labels = selected_dataset[label_column]

st.success(f"Selected samples: {len(selected_dataset)}")

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# DATASET OVERVIEW
# =========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">📊 Dataset Overview</div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Full Dataset Samples", len(dataset))

with c2:
    st.metric("Selected Samples", len(selected_dataset))

with c3:
    st.metric("Classes", num_classes)

with c4:
    st.metric("Text Column", text_column)

st.write("Label names:", label_names)

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# SAMPLE EXAMPLE
# =========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">📰 Example from Selected Sample</div>', unsafe_allow_html=True)

example_index = st.number_input(
    "Choose example index inside selected sample",
    min_value=0,
    max_value=len(selected_dataset) - 1,
    value=0
)

example = selected_dataset[int(example_index)]

st.markdown("#### Original Text")
st.info(str(example[text_column])[:1000])

st.markdown("#### Label")
st.write("Label number:", example[label_column])
st.write("Label name:", label_names[example[label_column]])

st.markdown("#### Cleaned Text")
st.success(clean_arabic(example[text_column])[:1000])

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# CLASS DISTRIBUTION
# =========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">📈 Class Distribution Based on Selected Sample</div>', unsafe_allow_html=True)

label_counts = Counter(selected_labels)

sorted_labels = sorted(label_counts.keys())
chart_names = [label_names[i] for i in sorted_labels]
chart_counts = [label_counts[i] for i in sorted_labels]

fig1, ax1 = plt.subplots(figsize=(10, 5))
ax1.bar(chart_names, chart_counts)
ax1.set_title("Class Distribution")
ax1.set_xlabel("Class")
ax1.set_ylabel("Number of Articles")
plt.xticks(rotation=35)
st.pyplot(fig1)

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# LENGTH ANALYSIS
# =========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">📏 Document Length Based on Selected Sample</div>', unsafe_allow_html=True)

lengths = [len(str(text).split()) for text in selected_texts]

avg_len = round(sum(lengths) / len(lengths), 2)
max_len = max(lengths)
min_len = min(lengths)

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Average Length", avg_len)

with c2:
    st.metric("Maximum Length", max_len)

with c3:
    st.metric("Minimum Length", min_len)

fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.hist(lengths, bins=50)
ax2.set_title("Document Length Distribution")
ax2.set_xlabel("Number of Words")
ax2.set_ylabel("Frequency")
st.pyplot(fig2)

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# IMBALANCE ANALYSIS
# =========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">⚖️ Imbalance Analysis Based on Selected Sample</div>', unsafe_allow_html=True)

majority = max(chart_counts)
minority = min(chart_counts)
imbalance_ratio = round(majority / minority, 2)

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Majority Class Count", majority)

with c2:
    st.metric("Minority Class Count", minority)

with c3:
    st.metric("Imbalance Ratio", imbalance_ratio)

if imbalance_ratio > 2:
    st.warning("The selected sample is imbalanced. Use class weights during training.")
else:
    st.success("The selected sample is reasonably balanced.")

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# BASELINE MODEL
# =========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">🧪 Baseline Model Based on Selected Sample</div>', unsafe_allow_html=True)

test_percent = st.slider(
    "Test percentage",
    min_value=10,
    max_value=40,
    value=20,
    step=5
)

max_features = st.slider(
    "TF-IDF max features",
    min_value=1000,
    max_value=20000,
    value=5000,
    step=1000
)

if st.button("Train and Test Baseline"):
    cleaned_texts = [clean_arabic(text) for text in selected_texts]

    if len(set(selected_labels)) < 2:
        st.error("The selected sample contains only one class. Increase sample size or use balanced sampling.")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            cleaned_texts,
            selected_labels,
            test_size=test_percent / 100,
            random_state=42,
            stratify=selected_labels
        )

        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2)
        )

        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        baseline_model = LogisticRegression(
            max_iter=500,
            C=0.5,
            class_weight="balanced"
        )

        baseline_model.fit(X_train_vec, y_train)

        y_pred = baseline_model.predict(X_test_vec)

        accuracy = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro")

        st.success("Baseline trained and tested successfully!")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric("Total Selected", len(selected_dataset))

        with c2:
            st.metric("Train Samples", len(X_train))

        with c3:
            st.metric("Test Samples", len(X_test))

        with c4:
            st.metric("Classes Used", len(set(selected_labels)))

        st.metric("Test Accuracy", round(accuracy, 4))
        st.metric("Macro F1 Score", round(macro_f1, 4))

        st.subheader("Classification Report")
        used_target_names = [label_names[i] for i in sorted(set(selected_labels))]
        st.text(
            classification_report(
                y_test,
                y_pred,
                labels=sorted(set(selected_labels)),
                target_names=used_target_names,
                zero_division=0
            )
        )

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# ARAMODERNBERT MODEL
# =========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">🤖 Required Model: AraModernBERT</div>', unsafe_allow_html=True)

st.write("""
Required model from the project guidelines:

**NAMAA-Space/AraModernBert-Base-V1.0**

This section tests long-context tokenization using the selected sample.
""")

if st.button("Load AraModernBERT"):
    with st.spinner("Loading AraModernBERT model..."):
        tokenizer, model = load_aramodernbert()

    st.success("AraModernBERT loaded successfully!")

    test_text = st.text_area(
        "Test text from selected sample",
        value=str(selected_dataset[0][text_column])[:1000],
        height=200
    )

    cleaned = clean_arabic(test_text)

    tokens_512 = tokenizer(
        cleaned,
        return_tensors="pt",
        max_length=512,
        truncation=True,
        padding=True
    )

    tokens_8192 = tokenizer(
        cleaned,
        return_tensors="pt",
        max_length=8192,
        truncation=True,
        padding=True
    )

    c1, c2 = st.columns(2)

    with c1:
        st.metric("Traditional BERT Limit", "512 tokens")
        st.write(tokens_512["input_ids"].shape)

    with c2:
        st.metric("AraModernBERT Long Context", "8192 tokens")
        st.write(tokens_8192["input_ids"].shape)

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# PIPELINE
# =========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">🧠 Pipeline</div>', unsafe_allow_html=True)

st.code("""
1. Select sample size
2. Explore selected sample
3. Clean Arabic text
4. Visualize selected sample
5. Analyze imbalance based on selected sample
6. Train/test baseline based on selected sample
7. Load AraModernBERT
8. Compare 512-token vs 8192-token tokenization
9. Prepare for fine-tuning
""")

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# STATUS
# =========================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">✅ Phase 1 Coding Status</div>', unsafe_allow_html=True)

st.success("✔ Sample-size controlled dataset")
st.success("✔ Charts update according to selected sample")
st.success("✔ Preprocessing")
st.success("✔ Imbalance analysis")
st.success("✔ Train/test baseline")
st.success("✔ Required AraModernBERT model integration")
st.info("Next: Fine-tune AraModernBERT in Phase 2")

st.markdown("</div>", unsafe_allow_html=True)