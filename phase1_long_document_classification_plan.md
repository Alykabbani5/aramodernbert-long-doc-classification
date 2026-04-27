# Long‑Document Classification using AraModernBERT (Phase 1)

## Overview

This project proposal focuses on building a **long‑document classification system for Arabic texts using the AraModernBERT encoder model**.  AraModernBERT is a recent Arabic adaptation of the ModernBERT architecture.  It uses a specialised tokenizer and a long‑context encoder that can process sequences up to **8 192 tokens**【914818041292135†L87-L109】, enabling it to model entire articles or legal documents without the 512‑token limitation of classical BERT models.  The model was trained on 100 GB of Arabic text using a custom vocabulary of 50 280 tokens and incorporates **alternating local and global attention, rotary positional embeddings (RoPE)** and tran­stok­enisation for stable long‑context performance【914818041292135†L87-L109】【440436866330917†L60-L90】.

**Phase 1 objectives**—according to the project rubric—include data exploration, preprocessing, imbalance handling, visualisation, literature review and a proposed pipeline/methodology【923252208768409†L60-L72】.  The final deliverables for this phase are a short 5‑minute presentation and a report covering these aspects.

## Data Selection and Exploration

### Choosing a dataset

The success of long‑document classification hinges on an appropriate dataset.  Candidate datasets include:

| Candidate dataset | Description | Considerations |
|---|---|---|
| **SANAD news dataset** | Collection of Arabic news articles covering topics such as politics, finance, health, sports, culture and technology.  It is publicly available and has been used to fine‑tune AraModernBERT for text classification【440436866330917†L131-L143】. | Articles can be long (hundreds to a few thousand tokens).  Some categories are under‑represented; class imbalance must be addressed. |
| **Arabic legal/Islamic texts** | Long documents such as legal verdicts, parliamentary debates or religious fatwas.  They offer natural long‑context structure (paragraphs and sections) and challenging vocabulary. | Domain‑specific vocabulary may require additional preprocessing.  Data access might require scraping or licensing. |
| **Custom corpus** | Team may compile a corpus by scraping Arabic news websites or academic papers. | Offers flexibility in domain and length; may require significant cleaning and labelling effort. |

**Assumption:** The team will use the **SANAD** dataset as a starting point because it is readily available and widely used for Arabic document classification【440436866330917†L131-L143】.  If the team chooses another corpus, similar exploration steps apply.

### Exploratory analysis

1. **Data ingestion and overview:** Load the dataset into a Pandas DataFrame.  Inspect the number of documents, class labels, average document length and maximum length.  For SANAD, expect seven topic classes.
2. **Class distribution:** Create bar charts showing the number of documents per class.  Identify imbalance—e.g., SANAD contains more politics and finance articles than health or culture articles【440436866330917†L131-L143】.
3. **Document length distribution:** Plot a histogram of document lengths (in tokens) to assess whether most documents fit within AraModernBERT’s 8 192‑token window.  Very long documents may require chunking or summarisation.
4. **Vocabulary and frequent terms:** Use word clouds or frequency plots to explore common tokens by class.  This helps in understanding domain‑specific vocabulary and informs preprocessing decisions.

## Data Preprocessing and Imbalance Handling

### Text cleaning and normalisation

Arabic text often contains diacritics, punctuation, elongated characters and variants of the same letter.  Preprocessing steps should include:

1. **Normalisation:** Unify different forms of alif (أ, إ, آ → ا), ha/ta marbouta (ة → ه) and remove tatweel (elongation marks).  Remove diacritics (tashkeel) and convert numbers into a standard form.
2. **Tokenisation:** Use AraModernBERT’s specialised tokenizer, which was trained with a vocabulary of 50 280 tokens【440436866330917†L60-L73】.  This ensures subword segmentation aligns with the model’s embeddings and supports long contexts.
3. **Stop‑word removal (optional):** While transformer models can learn to ignore stop words, removing extremely frequent function words may improve efficiency.
4. **Handling non‑Arabic content:** Remove Latin characters, URLs and emojis.  For corpora containing French/English code‑switching, decide whether to keep or remove those segments.

### Handling long documents

AraModernBERT natively handles sequences up to **8 192 tokens** thanks to alternating local/global attention and RoPE【914818041292135†L87-L109】.  However, some documents may exceed this limit.  Two strategies can be applied:

1. **Chunking:** Split very long documents into overlapping chunks (e.g., 7 500‑token segments with 500‑token overlap).  Classify each chunk separately and aggregate predictions (e.g., majority voting or averaging logits).  This prevents truncation while preserving context.
2. **Hierarchical summarisation:** Apply a summarisation model to reduce extremely long documents into shorter summaries before classification.  This can be considered later if chunking yields poor results.

### Managing class imbalance

The grading rubric allocates **6 points** for data exploration, preprocessing, imbalance handling and visualisation【923252208768409†L60-L72】.  Imbalance should be addressed explicitly:

* **Statistical analysis:** Quantify class imbalance ratio (e.g., ratio of minority to majority class).  In SANAD, some categories have much fewer samples than others【440436866330917†L131-L143】.
* **Resampling strategies:** Apply oversampling (duplication of minority class samples), undersampling (removing samples from majority classes) or hybrid methods (SMOTE‑NC) to balance the training set.
* **Cost‑sensitive learning:** Use class weights in the loss function to penalise misclassification of minority classes more heavily.  Focal loss or weighted cross‑entropy can be integrated during fine‑tuning.
* **Data augmentation:** Generate synthetic sentences using synonym replacement, back‑translation or contextual embeddings to enrich under‑represented classes.  Ensure augmented text preserves semantics and remains within the 8 192‑token window.

## Data Visualisation

Visualisation conveys insights to evaluators.  For the Phase 1 presentation:

1. **Class distribution bar chart:** Show the number of documents per category to illustrate imbalance.
2. **Document length histogram:** Display the distribution of token counts; highlight the 8 192‑token capacity of AraModernBERT.  Identify outliers requiring chunking.
3. **Word clouds or bar plots:** Illustrate frequent tokens or n‑grams for each class.  This demonstrates domain differences and supports the literature review discussion.
4. **Correlation heatmap:** If additional metadata (e.g., publication date, source) is available, plot correlations between variables and classes.

## Literature Review

The rubric allocates **2 points** for a literature review【923252208768409†L60-L72】.  Key themes to cover include:

1. **Limitations of classic Arabic BERT models:** Early models such as AraBERT, CAMeLBERT and MARBERT achieve strong performance on various tasks but are constrained by a **512‑token context limit** and absolute positional embeddings【914818041292135†L142-L153】.  These limitations hinder document‑level understanding and classification of long texts (news articles, legal documents, religious texts).
2. **Long‑context encoder architectures:** Review ModernBERT, Longformer, BigBird and other long‑context encoders.  Highlight the design of **ModernBERT**, which introduces alternating local and global attention, rotary positional embeddings and hardware‑aware design, allowing **native processing of sequences up to 8 192 tokens**【914818041292135†L170-L175】.
3. **AraModernBERT’s contributions:** The 2026 study shows that **transtokenized embedding initialization and native long‑context modelling** significantly improve Arabic language modelling【914818041292135†L87-L120】.  Transtokenization aligns a new Arabic tokenizer with existing pretrained embeddings, mitigating mismatches【914818041292135†L87-L103】.  The model achieves improved masked language modelling and downstream performance without instability【914818041292135†L118-L124】.  This makes it well‑suited for long‑document classification tasks.
4. **Arabic document classification:** Summarise previous work on Arabic news categorisation and topic classification using models like AraBERT, as well as classical machine learning approaches (SVM, CNN).  Discuss the SANAD dataset and similar corpora.  Review techniques for handling imbalanced classes and long documents (e.g., hierarchical attention networks, sliding windows).
5. **Long‑document classification methods:** Briefly survey hierarchical BERT (split and encode paragraphs then aggregate) and multi‑vector retrieval models (ColBERT)【914818041292135†L216-L220】.  These methods highlight the trade‑offs between encoding entire documents and chunk‑based approaches.

## Proposed Pipeline and Methodology (Phase 1)

The rubric assigns **2 points** for the pipeline and proposed methodology【923252208768409†L60-L72】.  The following pipeline satisfies Phase 1 requirements and prepares for Phase 2 implementation:

1. **Dataset acquisition and labelling:** Obtain the SANAD dataset or another long‑document corpus.  Ensure each document is labelled with a category.
2. **Exploratory data analysis (EDA):** Compute statistics (document counts, lengths, class distribution) and visualise them as described above.
3. **Preprocessing pipeline:**
   * Normalise Arabic text (remove diacritics, normalise alif variants, remove non‑Arabic characters).
   * Tokenise using AraModernBERT’s specialised tokenizer【440436866330917†L60-L73】.
   * Handle documents longer than 8 192 tokens via chunking with overlap.
   * Save processed data (token IDs, attention masks, labels) for training.
4. **Imbalance handling:** Apply resampling or class weighting during training to mitigate class imbalance.
5. **Model selection:** Choose AraModernBERT as the base model.  Fine‑tune it for multi‑class classification by attaching a classification head (softmax layer).  Use the model’s ability to handle long contexts, reducing the need for aggressive truncation.
6. **Training strategy:** Plan to split the dataset into training, validation and test sets.  Use cross‑entropy loss with class weights or focal loss.  Train for a small number of epochs (e.g., 3–5) with early stopping.  Record metrics (accuracy, F1, precision, recall) for Phase 2.
7. **Baseline comparison (optional):** Include a baseline using a shorter context model like AraBERT or logistic regression on TF‑IDF features.  This emphasises the benefit of long‑context modelling, but it can be deferred to Phase 2.
8. **Error analysis and interpretation:** Although evaluation belongs to Phase 2, plan to analyse misclassified documents and investigate whether errors stem from truncation, lexical ambiguity or dataset noise.

## Deliverables for Phase 1

Following the **grading rubric**【923252208768409†L60-L72】, the team should prepare:

1. **Report / short paper:** Document data exploration, preprocessing steps, imbalance handling, visualisation results, literature review and the proposed pipeline.  Use the research paper template provided in the guidelines.
2. **Presentation:** A concise 5‑minute presentation summarising key findings and methodology.  Include informative charts (class distribution, length distribution, sample tokens), a comparison of related work and a clear diagram of the proposed pipeline.
3. **Code (optional for Phase 1):** Provide scripts or notebooks for data exploration and preprocessing.  This demonstrates reproducibility and readiness for Phase 2 implementation.

### Grading rubric recap

The guidelines allocate points as follows for Phase 1【923252208768409†L60-L72】:

| Item | Points |
|---|---|
| Data exploration + preprocessing + imbalance handling + visualisation | **6** |
| Literature review | **2** |
| Pipeline & proposed methodology | **2** |
| **Total for Phase 1** | **10** |

By thoroughly addressing each component—providing visual insights, discussing related work and outlining a detailed pipeline—the project can maximise its Phase 1 score while laying a solid foundation for Phase 2.
