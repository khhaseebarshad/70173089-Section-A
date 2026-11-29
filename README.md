# AI-101 ML Assignment — Three Data Modalities

Repository: `70173089-Section-A`

| Name | Roll No. | Section | GitHub |
|---|---|---|---|
| Muhammad Haseeb Arshad | 70173089 | A | [khhaseebarshad](https://github.com/khhaseebarshad) |

**Instructor:** Dr. Muhammad Awais · The University of Lahore, Department of Intelligent Systems · Fall 2026

## Tasks

Graded tasks (one per pool): **A1, B1, C3**. The other six (A2, A3, B2, B3, C1, C2) are bonus tasks — all nine are completed.

| ID | Task | Notebook | Report | Run on |
|---|---|---|---|---|
| A1 | Breast cancer diagnosis | [A1_notebook.ipynb](A1_Breast_Cancer/A1_notebook.ipynb) | [PDF](A1_Breast_Cancer/report/70173089_A1_Report.pdf) | laptop CPU |
| A2 | Concrete compressive strength | [A2_notebook.ipynb](A2_Concrete_Strength/A2_notebook.ipynb) | [PDF](A2_Concrete_Strength/report/70173089_A2_Report.pdf) | laptop CPU |
| A3 | Dry bean variety recognition | [A3_notebook.ipynb](A3_Dry_Bean/A3_notebook.ipynb) | [PDF](A3_Dry_Bean/report/70173089_A3_Report.pdf) | laptop CPU |
| B1 | Fraudulent job-posting detection | [B1_notebook.ipynb](B1_Fake_Job_Postings/B1_notebook.ipynb) | [PDF](B1_Fake_Job_Postings/report/70173089_B1_Report.pdf) | laptop / Kaggle CPU |
| B2 | Wine critic-score prediction | [B2_notebook.ipynb](B2_Wine_Reviews/B2_notebook.ipynb) | [PDF](B2_Wine_Reviews/report/70173089_B2_Report.pdf) | Kaggle CPU (RAM) |
| B3 | Clothing review star rating | [B3_notebook.ipynb](B3_Clothing_Reviews/B3_notebook.ipynb) | [PDF](B3_Clothing_Reviews/report/70173089_B3_Report.pdf) | laptop / Kaggle CPU |
| C1 | English → Urdu NMT | [C1_notebook.ipynb](C1_English_Urdu_Translation/C1_notebook.ipynb) | [PDF](C1_English_Urdu_Translation/report/70173089_C1_Report.pdf) | Kaggle GPU T4 |
| C2 | XSum abstractive summarisation | [C2_notebook.ipynb](C2_News_Summarisation/C2_notebook.ipynb) | [PDF](C2_News_Summarisation/report/70173089_C2_Report.pdf) | Kaggle GPU T4 |
| C3 | Flickr8k image captioning | [C3_notebook.ipynb](C3_Image_Captioning/C3_notebook.ipynb) | [PDF](C3_Image_Captioning/report/70173089_C3_Report.pdf) | Kaggle GPU T4 |

## How to run

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```
1. Get each dataset as described in the task's `data/README.md`.
2. Open the task notebook **from inside its folder** and run all cells top to bottom (figures go to `figures/`).
3. Pool C notebooks: upload to Kaggle → *Settings → Accelerator → GPU T4*, *Internet ON*, attach the dataset where
   needed → *Run All* → *File → Download notebook* and commit the executed `.ipynb` plus the `figures/` folder.

Every notebook fixes `SEED = 42` (NumPy, scikit-learn, PyTorch) and fits all scalers, encoders, vectorisers and
tokenisers on the training split only. The test split is used once, for the final evaluation.

## Repository layout
```
<Task folder>/
  <ID>_notebook.ipynb   executed, with outputs
  figures/              plots + CSV tables used in the report
  data/README.md        how to download the dataset (data itself is git-ignored)
  report/70173089_<ID>_Report.pdf
  report/source/        .tex / .docx source
```

## GUI — AI-101 Model Studio (use all nine models in one app)

Every notebook's **last cell** saves its trained model to `<task folder>/models/`. The Pool A/B model bundles are included in this repo; the Pool C weights (up to ~560 MB) exceed GitHub's file limit and are in each Kaggle notebook's Output (`<ID>_models.zip`):

| Pool | What is saved | How to get it |
|---|---|---|
| A, B | `<ID>_bundle.joblib` (model + metadata) | run the notebook to the end on your laptop |
| C | `c1_seq2seq.pt` / `c2_summariser.pt` + `c2_m2/` / `c3_captioners.pt` (+ tokenizers) | run on Kaggle → download `<ID>_models.zip` from *Output* → unzip into `<task folder>/models/` |

Run the app from the repository root:
```bash
pip install -r requirements.txt -r app/requirements-app.txt
streamlit run app/app.py
```
The app opens at http://localhost:8501. Pages whose model files are missing explain how to create them.
Use the same scikit-learn version for the app as the one that trained the A/B models. C1 and C3 download
MarianMT / ResNet-50 weights the first time (internet needed once).

See [AI_DISCLOSURE.md](AI_DISCLOSURE.md) for the AI-use statement.

## Trained C-pool models (GitHub Release)

The C1-C3 deep-learning weights are too large for a normal git push (GitHub's limit is 100 MB per file), so they are attached to the release **models-v1**:
https://github.com/khhaseebarshad/70173089-Section-A/releases/tag/models-v1

| File | Task | Contents |
|---|---|---|
| C1_models.zip | C1 English-Urdu NMT | trained seq2seq checkpoints and tokenizer files |
| C2_models.zip | C2 XSum summarisation | fine-tuned BART and LSTM seq2seq checkpoints |
| C3_models.zip | C3 Flickr8k captioning | merge-model and Show-Attend-Tell checkpoints |

Unzip each into its task folder (e.g. `C2_News_Summarisation/`) to use the models in the Model Studio GUI. The A and B models are in each task's `models/` folder in the repo.
