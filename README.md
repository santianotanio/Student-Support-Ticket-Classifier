# Student Support Ticket Classifier
GDG on Campus, VIT Bhopal - AI/ML task round

Routes a short student complaint/query to one of four categories:
**academics, hostel, technical support, administration**.
If the model is not confident, the ticket is sent to **MANUAL REVIEW**.

## Setup
```bash
pip install -r requirements.txt
python generate_data.py      # creates data/tickets.csv (450 examples)
python train_evaluate.py     # trains, evaluates, saves model.pkl + confusion matrix images
python predict.py            # runs test cases, then lets you type your own tickets
streamlit run app.py         # web app (opens in the browser, same as the live demo)
```

## Live Demo
**Try it here: https://student-support-ticket-classifier.streamlit.app/**

Type a student complaint or query and the app returns the predicted category,
the confidence, and a bar chart of the probability for each category.
If the confidence is below 0.60, it shows a **MANUAL REVIEW** warning.
(The app may take a few seconds to wake up if it has been idle.)

Example outputs (threshold 0.60):

| Ticket | Output | Confidence |
|---|---|---|
| the fan in my hostel room is not working | hostel | 0.81 |
| my internal marks for physics are not updated | academics | 0.88 |
| the laptop in the lab keeps crashing | technical support | 0.79 |
| I need a fee receipt urgently | administration | 0.82 |
| I have a problem | MANUAL REVIEW | 0.36 |
| please help me | MANUAL REVIEW | 0.29 |
| what is the capital of France | MANUAL REVIEW | 0.44 |
| asdfgh qwerty | MANUAL REVIEW | 0.26 |

![App screenshot](app_screenshot.png)

## Files
| File | Purpose |
|------|---------|
| `generate_data.py` | Reproducible synthetic dataset generator (fixed seed 42) |
| `data/tickets.csv` | Generated dataset (`text`, `label`) |
| `text_utils.py` | Text cleaning: lowercase, remove punctuation, remove extra spaces |
| `train_evaluate.py` | Split, train 2 models, metrics, confusion matrices, mistakes, threshold study |
| `predict.py` | Prediction + manual review rule + test cases (unseen, ambiguous, irrelevant) |
| `app.py` | Streamlit web app: text box, predicted category, confidence, manual review warning |

## Dataset
450 synthetic tickets (about 110 per class). Most are made by filling sentence
templates with random words; about 30 are hand-written, including overlapping
cases such as "wifi not working in hostel room" (hostel vs technical support).
Because the data is synthetic and template-based, the scores below are likely
higher than they would be on real student messages.

## Method
1. Clean text (lowercase, remove punctuation, remove extra spaces).
2. Fixed stratified split: 80% train (360) / 20% test (90), `random_state=42`.
3. TF-IDF features. The vectorizer sits inside a `Pipeline`, so it is fitted on
   training data only (no test leakage).
4. Models: **Multinomial Naive Bayes (baseline)** and **Logistic Regression (alternative)**.

## Results (test set, 90 tickets)
| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Naive Bayes (baseline) | 0.978 | 0.978 |
| Logistic Regression | 0.967 | 0.966 |

Confusion matrices: `confusion_naive.png`, `confusion_logistic.png`.
Naive Bayes was selected (highest macro F1). The difference is only one ticket,
so the models are effectively equal on this small test set.

### Incorrect predictions explained
1. *"the gate closes too early, please extend the timing"* (true: hostel, predicted: administration)
   Both models. The sentence has no strong hostel word (no room, mess, warden, block). "extend" and
   "timing" appear in administration tickets ("extend the fee deadline", "office timings").
2. *"need a letter for bank account opening"* (true: administration, predicted: technical support)
   Both models. "need" and "account" are common in technical support tickets (account locked,
   need help), and "letter" is rare in training data.
3. *"I want to withdraw from the university, what is the process"* (true: administration, predicted: technical support)
   Logistic Regression only. The words are generic and appear in many classes, and "process" and
   "want to" are not strongly linked to administration.

Common cause: short sentences with generic words and few category-specific keywords.

## Manual review rule
`confidence` = highest class probability from `predict_proba`.
**If confidence < 0.60, the ticket is routed to MANUAL REVIEW.** Empty input is also sent to review.
The threshold was chosen from the threshold study printed by `train_evaluate.py`:
at 0.6 about 4% of test tickets go to review and the accuracy on the rest is highest;
at 0.7 about 14% go to review. With a test set of only 90 tickets this choice is approximate.

Tested in `predict.py`: ambiguous inputs ("I have a problem", "please help me"),
mixed-topic input, and irrelevant inputs ("what is the capital of France", random letters,
empty text) all go to MANUAL REVIEW.
A trade-off: some clear tickets with unfamiliar words (e.g. "the water cooler on my floor has stopped working")
are also sent to review, which is the safe direction to be wrong in.

## Limitations
- Synthetic data, so real-world accuracy would be lower.
- Bag-of-words (TF-IDF) ignores word order and meaning; unseen words are ignored.
- Confidence from Naive Bayes can be over-confident on long inputs.

## Acknowledgements
Libraries: pandas, scikit-learn, matplotlib, joblib, streamlit (all open source). No pretrained model
and no external LLM API is used. Code for streamlit (app.py) was written with help from an AI assistant (Claude by
Anthropic) and reviewed and understood by the author.