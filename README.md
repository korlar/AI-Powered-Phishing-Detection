# 🛡️ AI-Powered Phishing Detection

A research-grade, end-to-end machine learning system for detecting phishing URLs and emails. 

> **Status:** research prototype. The service runs locally (Docker or uvicorn) and has not been deployed in production.

This project implements a dual-classifier architecture using fine-tuned **RoBERTa** models. It features a high-performance **FastAPI** backend for serving inferences and a **Streamlit** frontend for an intuitive user experience.

### 🖥️ Streamlit Interface

The Streamlit dashboard provides three main tabs for interacting with the AI-Powered Phishing Detection system:

#### 1. 📧 Email Prediction Tab
Submit email content to classify it as Legitimate, Spam, or Phishing. The system parses embedded URLs and flags malicious items while showing local word-saliency explanations. It supports single email checks, batch pasting, and batch file uploads:

* **Single Email Check**:
  ![Single Email Prediction](docs/UI/Email%20Prediction%20Tab_screenshot.png)
* **Batch Paste (Text)**:
  ![Email Batch Prediction Paste Text](docs/UI/Email%20Batch%20Prediction%20Paste%20Text%20Tab.png)
* **Batch Upload (File)**:
  ![Email Batch Prediction Upload File](docs/UI/Email%20Batch%20Prediction%20Upload%20file%20Tab.png)

#### 2. 🔗 URL Prediction Tab
Directly check single or multiple URLs in real-time. It supports single URL checking, batch pasting, and batch file uploads:

* **Single URL Check**:
  ![Single URL Prediction](docs/UI/URL%20Prediction%20Tab_screenshot.png)
* **Batch Paste (Text)**:
  ![URL Batch Prediction Paste Text](docs/UI/URL%20Batch%20Prediction%20Paste%20Text%20Tab.png)
* **Batch Upload (File)**:
  ![URL Batch Prediction Upload File](docs/UI/URL%20Batch%20Prediction%20Upload%20file%20Tab.png)

#### 3. 📜 Prediction History Tab
Review past predictions, inspect aggregated confidence scores, or clear local logs.
![Prediction History Tab](docs/UI/Prediction%20History%20Tab_screenshot.png)

---

## 🧠 System Architecture

The AI-Powered Phishing Detection system is structured into two main components:
1. **Offline Pipeline**: Handles ingestion, preprocessing, and model training/validation.
2. **Runtime Architecture**: Coordinates client requests, authentication, rate limiting, dual-model prediction routing, aggregation, and prediction logs.

### Offline Pipeline
The offline pipeline builds the three versions of the data (v1 original, v2 corrected, v3 expanded email) and fine-tunes the RoBERTa models on each. Redraw both figures with `python3 scripts/draw_architecture.py`:

![Offline Pipeline](docs/Architectural_Framework/Part1_Offline_Pipeline.png)

### Runtime Architecture
The runtime architecture processes client submissions and routes them through preprocessing, model inference, and verdict aggregation:

![Runtime Architecture](docs/Architectural_Framework/Part2_Runtime_Architecture.png)

The following flowchart illustrates the detailed runtime request flow and middleware filters:

```mermaid
graph TD
    Client[Streamlit console or API client] -->|Request with JWT| Size{Body over 5 MB?}
    Size -->|Yes| TooLarge[413 Payload Too Large]
    Size -->|No| RateLimiter{Over 100 requests in 60 s?}
    RateLimiter -->|Yes| TooMany[429 Too Many Requests]
    RateLimiter -->|No| Auth{Token valid?}
    Auth -->|No| Reject[401 Unauthorized]
    Auth -->|Yes| Router[Predict router]

    Router -->|Email| EmailModel[Email RoBERTa v2]
    Router -->|Email| Extract[Link extraction]
    Router -->|URL| Normalise[Normalise, allowlist check, canonical form]
    Extract --> Normalise
    Normalise -->|Not allowlisted| URLModel[URL RoBERTa v3]
    Normalise -->|Allowlisted: safe| Aggregator[Verdict aggregation]

    EmailModel -->|Decides the email label| Aggregator
    URLModel -->|Advisory for emails, decides for URLs| Aggregator

    Aggregator --> Log[(SQLite audit store)]
    Aggregator -->|JSON response| Client
```

### Precedence & Security Policy
1. **Email verdict**: The email body is classified as Legitimate, Spam, or Phishing by the email model.
2. **Embedded URLs (advisory)**: URLs extracted from the email are scored by the URL model and any flagged URLs are listed in the verdict message. By default they do **not** change the email label: in evaluation, letting a high-confidence URL override the email verdict added thousands of false positives. Set `URL_OVERRIDE_ENABLED=true` to restore the override (threshold `URL_PHISHING_OVERRIDE_THRESHOLD`, default 0.80).
3. **Standalone URLs**: URL inputs are classified directly by the URL model (phishing if score &ge; `URL_THRESHOLD`, default 0.85).

---

## 📈 Model Performance & Evaluation

Both models were trained using fine-tuned **RoBERTa-Base** checkpoint models. Here are the evaluation metrics on hold-out test sets, along with the diagnostic plots generated during model validation.

### ✅ v2 models (email model served by default; URL model replaced by v3)

The v2 models were retrained on a corrected benchmark (explicit per-source labels, conflicting items dropped, URLhaus recovered, URLs canonicalised identically in training and serving, host-disjoint URL splits). See the paper, Section 8.

**Email (v2 test split, $N = 60,734$; only 733 phishing emails):** **99.05% accuracy**, **0.9430 macro F1**, **0.9990 macro ROC-AUC**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Legitimate (`0`)** | 0.9944 | 0.9954 | 0.9949 | 32,715 |
| **Spam (`1`)** | 0.9932 | 0.9863 | 0.9897 | 27,286 |
| **Phishing (`2`)** | 0.7691 | 0.9359 | 0.8443 | 733 |

**URL (host-disjoint v2 test split, $N = 166,991$, served threshold `0.85`):** **92.10% accuracy**, **0.9207 macro F1**, **1.22% FPR**, **0.9640 ROC-AUC**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Legitimate (`0`)** | 0.8712 | 0.9878 | 0.9258 | 83,370 |
| **Malicious (`1`)** | 0.9860 | 0.8544 | 0.9155 | 83,621 |

Known limitation: malicious bare domains (no path) are recovered only 72.51% of the time, because benign training URLs are mostly bare domains from popularity lists. The v3 URL model below rebuilds the URL data to address this.

![v1 vs v2 email confusion matrices](reports/v2_email_v1_vs_v2.png)

### 🧪 v3 email model (optional; research use, non-commercial)

Real phishing email is rarely published (it contains the personal data of the people it targets), so the v2 corpus has only 4,887 phishing emails. The v3 email corpus adds the real phishing we could obtain from public sources: the full Nazario archive, honeypot phishing from phishing_pot (labelled Phishing or Spam with written rules, from the subject and opening text), and the human-written PhishFuzzer emails. No synthetic email is used. Collector and honeypot mailbox addresses are removed, because the v2 model had learned one of them as a phishing cue (adding it to 1,000 spam emails raised v2 Phishing predictions from 6 to 248). The pool has 412,635 emails (11,682 phishing, 2.83%). Legitimate and Spam are capped at 24,500 each in the training split only, and the loss is class-weighted; validation and test keep the natural mix. See the paper, Section 9.

**Email (v3 test split, $N = 62,185$; 1,756 phishing emails):** **97.97% accuracy**, **0.9469 macro F1**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Legitimate (`0`)** | 0.9854 | 0.9892 | 0.9873 | 32,682 |
| **Spam (`1`)** | 0.9875 | 0.9688 | 0.9781 | 27,747 |
| **Phishing (`2`)** | 0.7943 | 0.9744 | 0.8752 | 1,756 |

**v2 versus v3 on the 4,475 v3 test emails that no model trained on (1,071 phishing):**

| Model | Accuracy | Macro F1 | Phishing precision | Phishing recall |
| :--- | :---: | :---: | :---: | :---: |
| v2 | 85.68% | 0.8226 | 0.9472 | 51.91% |
| v3 | 96.13% | 0.9602 | 0.9459 | 96.36% |

The v3 model catches far more of the phishing that v2 misses (95% CI for the recall gain: 41.55 to 47.54 percentage points) at the same phishing precision. The cost: it labels more spam as Phishing (full v2 test split: 636 spam emails versus 197 for v2; phishing precision 0.5196 versus 0.7691). A check of a random sample of 100 of the 409 such emails in the v3 test split (judged from their opening text) found that 79 are in fact phishing (mostly advance-fee fraud and bank login lures that the TREC spam corpora label Spam), so v3 phishing precision is probably underestimated. Use v3 when a missed phishing email is the costlier error. The app still serves v2 by default; select v3 with `EMAIL_MODEL_PATH=models/email-roberta-v3`. Two v3 sources are licensed CC BY-NC 4.0, so the v3 model is for non-commercial use.

![v3 email model on the v3 test split: confusion matrix and per-class scores](reports/v3_email_model_report.png)

### ✅ v3 URL model (served by default)

The v2 URL corpus pairs mostly bare legitimate domains (81.9% of the legitimate class, from popularity lists) with full malicious URLs, so the v2 URL model flags many ordinary links with a path: on links taken from real legitimate email it flags 28.83%. The v3 URL corpus adds Common Crawl page URLs (CC-MAIN-2026-47), a 2026 Tranco list, links from the legitimate emails of the v2 email corpus, and phishing feeds downloaded on 20 December 2026 (Phishing.Database, PhishTank, OpenPhish). Kaggle "defacement" rows, link shorteners labelled malicious, and URLs on hosts listed as malicious are removed; both classes are matched on URL shape (bare / path / query) and length; splits are by registrable domain. 1,140,270 URLs (564,490 legitimate / 575,780 malicious). See the paper, Section 10.

**v2 versus v3 at threshold `0.85`:**

| Test set | Measure | v2 URL | v3 URL |
| :--- | :--- | :---: | :---: |
| v3 test URLs from hosts neither model trained on (160,465) | False positive rate | 22.71% | 2.36% |
| | Malicious recall | 84.53% | 82.18% |
| | Macro F1 / ROC-AUC | 0.8073 / 0.9053 | 0.9015 / 0.9660 |
| Links in real legitimate email (4,048) | Flagged | 28.83% | 18.01% |
| Links in real phishing email (5,992) | Flagged | 84.35% | 68.81% |
| ... on domains outside the Tranco top-1M (2,090) | Flagged | 89.76% | 85.93% |

The cost is 2.11 to 2.59 points of malicious recall on unseen hosts (95% CI). Most phishing-email links that v3 no longer flags are images, logos and genuine brand links on popular domains, which count as malicious only because the email is phishing. On the old v2 test split v3 looks weaker only because of the 13,832 defacement rows it was deliberately not trained on (without them: recall 78.79% vs 79.68%). Remaining weaknesses: malicious bare domains (57.44% recall on unseen hosts) and links in private email (49.76% flagged). The app serves the v3 URL model by default; select the previous model with `URL_MODEL_PATH=models/url-roberta-v2` (both use the `canonical` input format).

### 🗄️ Original models (v1, superseded)

The v1 figures below were measured on the original benchmark, which the paper's audit (Section 7.7) shows to be affected by label conflicts, host leakage and a scheme-prefix artifact. They are kept for reproducibility; select the v1 models with `EMAIL_MODEL_PATH=models/email-roberta URL_MODEL_PATH=models/url-roberta URL_MODEL_INPUT=raw`.

#### 📧 v1 Email Classification Model (3-Class)
- **Active Test Split ($N = 60,974$)**: **94.85% Accuracy**, **0.9285 Macro F1**, **0.9850 Macro ROC-AUC**, **96.69% Phishing Recall**

| Class | Precision | Recall | F1-Score | Support ($N = 60,974$) |
| :--- | :---: | :---: | :---: | :---: |
| **Legitimate (`0`)** | 0.9922 | 0.9956 | 0.9939 | 32,426 |
| **Spam (`1`)** | 0.9769 | 0.8438 | 0.9055 | 16,689 |
| **Phishing (`2`)** | 0.8178 | 0.9669 | 0.8861 | 11,859 |

#### 📊 Performance Diagnostics (Email Model)
Below are the confusion matrix and classification report visualizations generated on the active held-out test split of **60,974** samples (`data/processed/email_test.csv`):

| Confusion Matrix | Classification Report |
| :---: | :---: |
| ![Email Confusion Matrix](reports/v1_email_confusion_matrix.png) | ![Email Classification Report](reports/v1_email_classification_report.png) |

**Detailed Explanation of Email Evaluation Metrics ($N = 60,974$):**
- **Legitimate Email Detection (Class 0)**: Achieves **99.56% recall** (32,284 correct classifications out of 32,426, with only 72 misclassified as Phishing — a **0.22% strict false positive rate**, or **0.19%** at the default `0.70` threshold).
- **Spam Detection (Class 1)**: Reaches **97.69% precision** and **84.38% recall** (14,082 correct out of 16,689). Remaining errors are concentrated along the `Spam` $\to$ `Phishing` boundary (2,483 samples) due to shared promotional urgency cues and coarse filename-level label mappings in legacy spam corpora.
- **Phishing Detection (Class 2)**: Achieves **96.69% recall** (11,467 correct out of 11,859, outperforming a `TF-IDF + LinearSVC` baseline at 76.20% recall by **+20.49 percentage points** and reducing missed phishing emails by **86.1%** from 2,822 to 392).

---

#### 🔗 v1 URL Classification Model (2-Class)
- **Active Test Split ($N = 217,419$)**: **94.94% Accuracy** & **0.9494 Macro F1** at threshold `0.50` (**95.05% Accuracy** & **0.9504 Macro F1** at `0.70`; **94.98% Accuracy**, **98.98% Phishing Precision**, and **0.93% FPR** at the default `0.85` threshold), **0.9823 ROC-AUC**

| Class | Precision (`0.50` / `0.85`) | Recall (`0.50` / `0.85`) | F1-Score (`0.50` / `0.85`) | Support ($N = 217,419$) |
| :--- | :---: | :---: | :---: | :---: |
| **Legitimate (`0`)** | 0.9242 / 0.9158 | 0.9791 / 0.9907 | 0.9509 / 0.9518 | 108,710 |
| **Phishing (`1`)** | 0.9778 / 0.9898 | 0.9197 / 0.9089 | 0.9479 / 0.9477 | 108,709 |

#### 📊 Performance Diagnostics (URL Model)
Below are the confusion matrix and classification report visualizations generated on the active held-out test split of **217,419** samples (`data/tokenized/url/test`):

| Confusion Matrix | Classification Report |
| :---: | :---: |
| ![URL Confusion Matrix](reports/v1_url_confusion_matrix.png) | ![URL Classification Report](reports/v1_url_classification_report.png) |

**Detailed Explanation of URL Evaluation Metrics ($N = 217,419$):**
- **Legitimate URL Detection**: Achieves **97.91% recall** at threshold `0.50` (106,438 correct out of 108,710) and **99.07% recall** at the default `0.85` threshold (107,696 correct, reducing false positives to 1,014 or **0.93% FPR**).
- **Phishing URL Detection**: Achieves **97.78% precision** and **91.97% recall** at `0.50` (**98.98% precision** and **90.89% recall** at `0.85`), outperforming a `TF-IDF + LinearSVC` baseline ($N = 217,419$) by **+3.37 macro F1 points**.

---

## 🚀 Quick Start (Docker)

The easiest way to run the entire stack (FastAPI Backend + Streamlit UI) is via Docker Compose:

```bash
docker compose up --build
```
Once running, open **http://localhost:8501** in your browser.
* **Demo Credentials:** `admin` / *(the value you set for `DEMO_PASSWORD` in your `.env`)*

> [!WARNING]
> **⚠️ Demo Credentials:** The system uses a mock user database driven by the `DEMO_PASSWORD` environment variable ([auth.py](backend/api/auth.py)). The password never appears in source code — it lives only in your local `.env` file (which is gitignored). Do **not** deploy this system with a simple demo password in production. Replace the authentication backend with a proper database or an external identity provider (IdP).

---

## 💻 Local Development Setup

To run the applications locally outside of Docker:

```bash
# 1. Clone the repository
git clone https://github.com/korlar/AI-Powered-Phishing-Detection.git
cd AI-Powered-Phishing-Detection

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and set your HF_TOKEN, JWT_SECRET, and DEMO_PASSWORD

# 5. Run the test suite
python -m pytest

# 6. Start both backend & frontend (via Makefile)
make dev
```

Alternatively, run them in separate terminals:
```bash
# Terminal 1 — FastAPI Backend (http://localhost:8000)
make backend

# Terminal 2 — Streamlit Frontend (http://localhost:8501)
make frontend
```

---

## 📊 Datasets Used & Class Distributions

The system automatically scans and integrates datasets placed in the `data/raw/` directory:

- **v3 email additions** (in `data/raw/v3_phishing/`, `.mbox`/`.eml`/JSON only): full Nazario phishing archive (CC BY 4.0), phishing_pot honeypot emails (CC BY-NC 4.0, English subset labelled with written rules), PhishFuzzer human-written seed emails (CC BY-NC 4.0).
- **Email Datasets**: CEAS 2008, Enron legitimate corpus, Ling-Spam, Nazario phishing corpus, Nigerian Fraud corpus, SpamAssassin public corpus, TREC datasets, and public Hugging Face datasets (`Gunjand07`, `SchoolP`, `pleasenotagain`, `SetFit/enron_spam`, `Teddyha`, `luongnv89`, `JinqiangDing`, `NatalieBob`, `deevyanshu`, `shivahoody007`).
- **v3 URL additions** (in `data/url_v3_sources/`, not `data/raw/`): Common Crawl CC-MAIN-2026-47 page URLs, Tranco top-1M (2026), Phishing.Database active phishing links (MIT), PhishTank verified-online dump, OpenPhish community feed, all retrieved 20 December 2026; plus links extracted from the legitimate emails of the v2 email corpus.
- **URL Datasets**: Kaggle Malicious URLs (651k), Tranco Top Domains (benign baseline), Majestic Million (benign baseline), and the PhishTank feed (the URLhaus feed is ingested but contributes 0 rows because its `url_status` column is mis-detected as the label), plus Hugging Face datasets (`flwrlabs`, `mahmoud0333`, `pirocheto`).

**Dataset credits.** The datasets are not redistributed here; please cite the original sources if you use them.

- Email benchmark files: Champa, Rabbi and Zibran, [Phishing Email Curated Datasets](https://doi.org/10.5281/zenodo.8339691) (CC BY 4.0).
- Nazario phishing corpus: J. Nazario, [monkey.org/~jose/phishing](https://monkey.org/~jose/phishing/) (CC BY 4.0).
- Phishing Pot: rf-peixoto, [GitHub](https://github.com/rf-peixoto/phishing_pot) and [LinkedIn](https://www.linkedin.com/in/rf-peixoto) (CC BY-NC 4.0).
- Common Crawl: [commoncrawl.org](https://commoncrawl.org/) (Common Crawl terms of use).
- Tranco: Le Pochat et al., "Tranco: A Research-Oriented Top Sites Ranking Hardened Against Manipulation", NDSS 2019, [tranco-list.eu](https://tranco-list.eu/).
- Phishing.Database: [GitHub](https://github.com/Phishing-Database/Phishing.Database) (MIT).
- PhishTank: [phishtank.org](https://phishtank.org/); OpenPhish: [openphish.com](https://openphish.com/).
- PhishFuzzer: R. Toth, N. Gruschka and T. Bisztray, "The Phish, The Spam, and The Valid: Generating Feature-Rich Emails for Benchmarking LLMs", CYBERSEC 2026, [arXiv:2511.21448](https://arxiv.org/abs/2511.21448) (CC BY-NC 4.0).

### 🥧 Dataset Distributions: Before vs. After Processing

To build robust, unbiased classifiers, the raw dataset sources undergo a standardized pipeline of label mapping, deduplication, cleaning, and balancing. Below are the class distribution visualizations (pie charts) before and after these pipeline runs:

#### 1. Email Dataset Distribution (Original vs. Cleaned)
The 21 combined raw email datasets (**631,358** raw email rows spanning ~15.4M physical text lines) are processed to extract bodies, normalize text, and map classes. The full natural class distribution is retained without downsampling to preserve maximum training signal. After cross-corpus deduplication and label mapping, this yields a combined corpus of **406,491** unique emails across `Legitimate` (216,170; 53.18%), `Spam` (111,259; 27.37%), and `Phishing` (79,062; 19.45%) classes (split 70/15/15 into 284,543 train, 60,974 validation, and 60,974 test samples).

![Email Dataset Distribution](reports/v1_email_distribution.png)

#### 2. URL Dataset Distribution (Original vs. Cleaned vs. Balanced via Undersampling)
The URL datasets are unified from different sources, deduplicated, and normalized. Legitimate URLs are randomly undersampled to match the size of the malicious class to prevent classifier bias. This produces a balanced dataset of **1,449,454 samples** (724,727 per class) from an unbalanced pool of **2,873,456** cleaned URLs (4,627,368 labelled raw rows).

![URL Dataset Distribution](reports/v1_url_distribution.png)

The two charts above describe the original (v1) corpora. The corrected corpora are shown below.

#### 3. v2 Email and URL Distributions (corrected benchmark)
Explicit per-source labels, four unusable email sources excluded, conflicting items dropped, URLs canonicalised, URLhaus recovered. Email: **404,895** emails (Legitimate 218,097, Spam 181,911, Phishing 4,887). URL: **1,140,272** balanced URLs (570,136 per class), split by hostname.

![v2 Email Dataset Distribution](reports/v2_email_distribution.png)

![v2 URL Dataset Distribution](reports/v2_url_distribution.png)

#### 4. v3 Email Distribution (added real phishing; real data only)
The v2 emails plus 8,796 newly added real emails give a pool of **412,635** emails (Legitimate 218,109, Spam 182,844, Phishing 11,682). The training split caps Legitimate and Spam at 24,500 each (57,173 emails, 14.3% phishing); validation (60,970) and test (62,185) keep the natural mix. Full balance would keep only 5.35% of the Legitimate and 6.36% of the Spam training emails, because little real phishing is public.

![v3 Email Dataset Distribution](reports/v3_email_distribution_retrained.png)

#### 5. v3 URL Distribution (path-matched legitimate URLs)
Loaded 6,620,927 rows (cleaned v2 rows plus the new sources) -> cleaned pool of **2,954,222** URLs -> **1,140,270** URLs matched on shape and length, split by registrable domain (797,815 / 168,327 / 174,128). Bare domains: 37.8% of legitimate and 37.0% of malicious URLs (v2: 81.9% and 41.9%).

![v3 URL Dataset Distribution](reports/v3_url_distribution.png)

![URL shape per class, v2 vs v3](reports/v3_url_shape_v2_vs_v3.png)

---

## 🔌 API Endpoints

The backend API is served by FastAPI. Auto-generated interactive Swagger documentation is available at `/docs` (e.g. [http://localhost:8000/docs](http://localhost:8000/docs)) when running locally.

### 🔑 Authentication
- **`POST /token`**
  - **Description**: Exchanges user credentials for an OAuth2 JWT access token.
  - **Content-Type**: `application/x-www-form-urlencoded`
  - **Parameters**: `username` (string), `password` (string).
  - **Response**: `{"access_token": "...", "token_type": "bearer"}`

### 🧠 Inference
- **`POST /api/v1/predict`**
  - **Description**: Evaluates a single URL or email text for phishing.
  - **Headers**: `Authorization: Bearer <token>`
  - **Payload**:
    ```json
    {
      "text": "The content to classify",
      "input_type": "email",
      "explain": true
    }
    ```
  - **Response**: Details of prediction and word saliency maps. See [schemas/predict.py](file:///workspace/backend/schemas/predict.py).

- **`POST /api/v1/predict/batch`**
  - **Description**: Evaluates a batch of URLs or email texts in bulk (max batch size: 32).
  - **Headers**: `Authorization: Bearer <token>`
  - **Payload**:
    ```json
    {
      "items": [
        {"text": "First sample", "input_type": "email", "explain": false},
        {"text": "https://example.com", "input_type": "url", "explain": false}
      ]
    }
    ```
  - **Response**: A `BatchPredictResponse` object containing `results`, `total_processed`, and `phishing_detected`.

### 📜 History & Management
- **`GET /api/v1/history`**
  - **Description**: Retrieves the list of recent prediction logs (up to 100).
  - **Headers**: `Authorization: Bearer <token>`
  - **Response**: `{"history": [...]}`

- **`DELETE /api/v1/history`**
  - **Description**: Clears all logged prediction history from the database.
  - **Headers**: `Authorization: Bearer <token>`
  - **Response**: `{"status": "success", "message": "Prediction history cleared."}`


---

## ⚙️ Configuration & Environment

All settings are configured via the `.env` file (copy from `.env.example` to get started). Required and optional variables:

| Variable | Required | Description | Default |
|---|:---:|---|---|
| `HF_TOKEN` | ✅ | Hugging Face access token for downloading gated models | — |
| `JWT_SECRET` | ✅ | Secret key used to sign JWT access tokens | — |
| `DEMO_PASSWORD` | ✅ | Password for the demo `admin` user (never committed to source) | — |
| `EMAIL_THRESHOLD` | ➖ | Below this probability, an email result is marked "low confidence"; the label is always the most probable class and the confidence is its probability | `0.70` |
| `URL_THRESHOLD` | ➖ | Confidence threshold for flagging a URL as phishing | `0.85` |
| `URL_OVERRIDE_ENABLED` | ➖ | Let a high-confidence phishing URL override the email verdict. Off by default: on the v2 test set it added thousands of false positives (see the paper, Section 8.6); flagged URLs are reported as advisory text instead | `false` |
| `URL_PHISHING_OVERRIDE_THRESHOLD` | ➖ | URL confidence needed to override the email verdict (only when `URL_OVERRIDE_ENABLED=true`) | `0.80` |
| `EMAIL_MODEL_PATH` | ➖ | Email model directory (`models/email-roberta-v3` selects the v3 email model; non-commercial use) | `models/email-roberta-v2` |
| `URL_MODEL_PATH` | ➖ | URL model directory | `models/url-roberta-v3` |
| `URL_MODEL_INPUT` | ➖ | URL string format sent to the URL model: `canonical` (no scheme/www./trailing slash; v2 models) or `raw` (v1 models). Must match the model | `canonical` |
| `MAX_BATCH_SIZE` | ➖ | Maximum items per batch API request | `32` |
| `ALLOWED_ORIGINS` | ➖ | Comma-separated CORS allowed origins | `http://localhost:8501` |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | ➖ | JWT token lifetime in minutes | `30` |

---

## 🛠️ Repository Layout

- `backend/`: FastAPI application, authentication, rate limiting, and API routes
- `frontend/`: Streamlit demo UI
- `configs/`: Model and training configuration
- `docs/`: PRD and planning documents
- `src/preprocess/`: Email parsing, URL normalization, dataset splitting
- `src/models/`: RoBERTa training and evaluation scripts
- `src/pipeline/`: Inference and unified verdict aggregation
- `scripts/`: Utility scripts for EDA, evaluation (`evaluate_v2.py`, `evaluate_v3_email.py`), paper tables, building docs, and testing
- `data/processed_v2/`, `data/processed_v3/`, `data/processed_v3_url/`: corrected (v2), expanded email (v3) and rebuilt URL (v3 URL) corpora with provenance files
- `tests/`: Unified pytest test suite
