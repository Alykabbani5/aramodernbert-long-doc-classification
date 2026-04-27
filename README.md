# Long‑Document Classification Project

This project implements a long‑document classification system for Arabic texts using the **AraModernBERT** model and a baseline logistic regression.  The goal is to compare the performance of a classic 512‑token BERT architecture with AraModernBERT’s long‑context ability (up to 8 192 tokens) for classifying Arabic news articles.

## Contents

- **phase1_long_document_classification_plan.md** – A detailed plan for Phase 1, covering data exploration, preprocessing, imbalance handling, visualisation, literature review and the proposed pipeline.
- **long_document_classification.py** – Python script that loads the SANAD dataset, preprocesses Arabic text, handles class imbalance via class weights, fine‑tunes AraModernBERT for multi‑class classification, evaluates performance and trains a baseline TF‑IDF + logistic regression model.
- **requirements.txt** – List of Python dependencies to install in your environment.

## Getting Started

1. Install dependencies (preferably in a virtual environment):

   ```bash
   pip install -r requirements.txt
   ```

2. Run the script to download the SANAD dataset, preprocess it and start training:

   ```bash
   python long_document_classification.py --epochs 3 --batch_size 1 --learning_rate 5e-5 --output_dir ./model_output
   ```

   Adjust `epochs` and `batch_size` to suit your hardware.  Training on a GPU is recommended.

3. After training, evaluate the model on the test set.  The script prints accuracy, precision, recall and F1‑score for both the AraModernBERT model and the baseline logistic regression.

4. Refer to `phase1_long_document_classification_plan.md` for guidance on how to structure your presentation, literature review and methodology.

## Notes

- The script uses the Hugging Face `datasets` and `transformers` libraries to load SANAD and fine‑tune AraModernBERT.  Ensure you have internet access when first running the script so the dataset and model can be downloaded.
- If documents exceed 8 192 tokens, the script truncates them to the maximum supported length.  You can modify the `max_length` parameter in `long_document_classification.py` to implement chunking instead.
- The baseline logistic regression uses TF‑IDF features with a maximum of 20 000 terms and may require more memory.  Adjust the `max_features` in the script if needed.

