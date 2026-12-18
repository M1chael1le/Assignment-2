# Bank Term Deposit Prediction

## Business Problem
A Portuguese bank runs phone campaigns to sell term deposits. This model predicts whether a client will subscribe before they are called, so the call center can focus on likely buyers.

## Dataset
UCI Bank Marketing (bank-additional.csv, 4,119 rows, 20 features): https://archive.ics.uci.edu/dataset/222/bank+marketing
Target: `y` (yes/no)

## Dropped Columns
- `duration`: call length is only known after the call ends, so it can't be used to decide who to call. It also leaks the answer, since long calls usually mean a yes.
- No ID column exists in this dataset.

## How to Run

```bash
git clone https://github.com/M1chael1le/Assignment-2
cd Assignment-2
uv sync
uv run discovery.py          # runs PyCaret and scikit-learn, saves model.joblib
uv run fastapi dev main.py   # starts the API at http://127.0.0.1:8000
```

Open http://127.0.0.1:8000/docs to try the `/predict` endpoint in the browser.

## Repository Contents
- `discovery.py` runs the PyCaret comparison and the scikit-learn pipeline, then saves `model.joblib`
- `main.py` is the FastAPI app that loads `model.joblib` once at startup and serves `POST /predict`
- `model.joblib` is the trained scikit-learn pipeline
- `data/` holds the dataset and its description file
- `images/` holds the screenshots
- `pyproject.toml` and `uv.lock` pin the dependencies

## Sample Request

`POST /predict`

Input:
```json
{
  "age": 30,
  "job": "blue-collar",
  "marital": "married",
  "education": "basic.9y",
  "default": "no",
  "housing": "yes",
  "loan": "no",
  "contact": "cellular",
  "month": "may",
  "day_of_week": "fri",
  "campaign": 2,
  "pdays": 999,
  "previous": 0,
  "poutcome": "nonexistent",
  "emp.var.rate": -1.8,
  "cons.price.idx": 92.893,
  "cons.conf.idx": -46.2,
  "euribor3m": 1.313,
  "nr.employed": 5099.1
}
```

Output:
```json
{"prediction": "no", "probability_yes": 0.07}
```

## Screenshots

PyCaret model comparison:
![PyCaret comparison table](images/compare_models.png)

Confusion matrix of the best PyCaret model:
![Confusion matrix](images/Confusion%20Matrix.png)

Successful API call:
![API prediction](images/Prediction.png)

## Comparing the Workflows

**Efficiency.** PyCaret took 17.0 seconds and 7 lines of code. scikit-learn took 0.1 seconds and 34 lines of code. Both counts include imports but leave out timing lines and comments. The times don't compare directly. PyCaret trained 14 models with 10-fold cross-validation, while scikit-learn trained one model once. The scikit-learn version also only worked because PyCaret had already shown that Logistic Regression was the best choice. PyCaret was more efficient for finding a model, and scikit-learn gave more control once I knew what I wanted.

**Why the scores differ.** Both workflows used Logistic Regression, so the difference comes from how the scores were measured and not from the model. PyCaret's 0.9018 accuracy and 0.8823 F1 are averages over 10 cross-validation folds on the 2,883 training rows. My scikit-learn numbers come from one held-out test set of 1,236 rows that the model never saw during training, which gave 0.8956 accuracy and 0.8712 weighted F1. One test set is a single estimate that depends on which rows landed in it, while the CV score averages 10 different splits. The held-out scores are only 0.006 lower on accuracy and 0.011 lower on F1, so the model is not overfitting and the CV estimate holds up on new data. PyCaret's Recall, Precision and F1 are weighted across both classes, which is why its Recall matches its Accuracy.

**Metric that matters.** Recall on the "yes" class matters most because the two kinds of mistakes cost the bank very different amounts. A false positive means an agent spends a few minutes on a call that goes nowhere. A false negative means the bank never calls someone who would have opened a term deposit, so it loses the deposit and the interest margin it would have earned on it. One lost deposit is worth much more than one wasted call, so the bank should accept more wasted calls in exchange for finding more buyers. Accuracy hides this problem. Only about 11% of clients subscribe, so the Dummy Classifier scored 0.8904 accuracy by always predicting "no" and finding zero buyers. My model's yes-class recall on the test set is 0.19, which means it found 25 of the 135 subscribers and missed 110. Its yes-class precision is 0.57, so 25 of its 44 "yes" predictions were correct. Sorting PyCaret by Recall would not fix this, since its weighted Recall is the same as accuracy. To improve it, I would use `class_weight="balanced"` or lower the 0.5 cutoff, and judge the model on yes-class recall.

## Prediction Experiment

I sent two clients that were identical except for their history with past campaigns. Client A had never been contacted before. Client B had been contacted 6 days earlier in a previous campaign and said yes. To make Client B realistic, I changed `pdays`, `previous` and `poutcome` together.

| Field | Client A | Client B |
|---|---|---|
| age | 30 | 30 |
| job | blue-collar | blue-collar |
| marital | married | married |
| education | basic.9y | basic.9y |
| default | no | no |
| housing | yes | yes |
| loan | no | no |
| contact | cellular | cellular |
| month | may | may |
| day_of_week | fri | fri |
| campaign | 2 | 2 |
| **pdays** | **999** | **6** |
| **previous** | **0** | **1** |
| **poutcome** | **nonexistent** | **success** |
| emp.var.rate | -1.8 | -1.8 |
| cons.price.idx | 92.893 | 92.893 |
| cons.conf.idx | -46.2 | -46.2 |
| euribor3m | 1.313 | 1.313 |
| nr.employed | 5099.1 | 5099.1 |

| | Client A | Client B |
|---|---|---|
| Output | `{"prediction": "no", "probability_yes": 0.07}` | `{"prediction": "no", "probability_yes": 0.19}` |

The model almost tripled the probability for Client B, which makes sense for the business. In the data, 64.8% of clients whose last campaign was a success subscribed again, compared with 8.3% of clients who had never been contacted. A client who already bought from the bank once is one of the best leads it has.

Both clients were still labeled "no" because the model only predicts "yes" when the probability is above 0.5, and with only 11% of clients subscribing it rarely gets there. This is the same reason its yes-class recall is only 0.19. For the bank, the probability is more useful than the label. Client B should be called well before Client A, so the call center should work through clients in order of probability, or lower the cutoff, instead of only calling clients the model labels "yes."

## AI Use

I used Claude for most of the code in this project. It wrote the PyCaret and scikit-learn sections of discovery.py, the FastAPI app in main.py, and first drafts of parts of this README. I chose the dataset after Claude pointed out that my first choice, the Car Evaluation dataset, was synthetic and had no numeric features. I ran every script myself, took the screenshots, chose what to test in the prediction experiment, and checked the results against the data. I split it this way because most of the code is standard boilerplate, and I wanted to spend my time understanding the results instead of typing setup code.

One thing the AI left out was input checking in the API. During an earlier experiment I typed "november" instead of "nov," and the API accepted it without any error. The model had never seen that value, so it quietly ignored the month and returned a misleading probability. I only caught it because the result looked off. A better version would limit each categorical field to the values found in the training data. I also checked the AI's interpretation of my experiment by calculating the actual subscribe rate for each `poutcome` value myself before writing it up.
