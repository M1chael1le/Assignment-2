## Business Problem
A Portuguese bank runs phone campaigns to sell term deposits. This model predicts whether a client will subscribe before they are called, so the call center can focus on likely buyers.

## Dataset
UCI Bank Marketing (bank-additional.csv, 4,119 rows, 20 features): https://archive.ics.uci.edu/dataset/222/bank+marketing
Target: `y` (yes/no)

## Dropped Columns
- `duration`: call length is only known after the call ends, so it can't be used to decide who to call. It also leaks the answer, since long calls usually mean a yes.
- No ID column exists in this dataset.


## Comparing the Workflows

**Efficiency.** PyCaret took 17.0 seconds and scikit-learn took 0.1 seconds, but the times don't compare directly. PyCaret trained about 15 models with 10-fold cross-validation, while scikit-learn trained one model once. PyCaret needed about 6 lines of code and chose the model for me. The scikit-learn version needed about 30 lines and only worked because PyCaret had already shown that Logistic Regression was the best choice. PyCaret was more efficient for finding a model, and scikit-learn gave more control once I knew what I wanted.

**Why the scores differ.** PyCaret's scores are averages across 10 cross-validation folds on the training data. My classification report uses one held-out test set of 1,236 rows, so the numbers differ slightly. PyCaret reported 0.9018 accuracy and 0.8823 F1. Scikit-learn reported 0.90 accuracy and 0.87 weighted F1. PyCaret's Recall, Precision and F1 are weighted across both classes, which is why its Recall matches its Accuracy.

**Metric that matters.** Recall on the "yes" class matters most. Only about 11% of clients subscribe, so accuracy is misleading. The Dummy Classifier scored 0.8904 accuracy by always predicting "no." Missing a likely subscriber costs the bank a sale, while an extra call costs little. My model's recall for "yes" is only 0.19, so it misses most subscribers. To improve it, I would rank models by recall or use `class_weight="balanced"`.

## Prediction Experiment

I sent the same client twice and changed only the month of contact.

| Input change | Prediction | Probability of "yes" |
|---|---|---|
| month = "may" | no | 0.07 |
| month = "nov" | no | 0.05 |

Both predictions were "no," and the probability dropped slightly from 0.07 to 0.05. This does not fully make sense for the business. In the raw data, about ___% of May clients subscribed compared with ___% of November clients, so I expected November to score higher.

The likely reason is that the economic features in this dataset, like `euribor3m`, `emp.var.rate` and `nr.employed`, are tied to when the call happened. My test client kept May's economic values but had November as the month, which is a combination that never appears in real data. Logistic Regression judges each feature's effect while holding the others fixed, so the month effect it learned is not the same as the raw subscribe rate by month.

The prediction stayed "no" because the model almost never predicts "yes," which matches its recall of 0.19. For the bank, the probability is more useful than the label, since it can rank which clients to call first.

Both predictions were "no," and the probability dropped slightly from 0.07 to 0.05. This does not fully make sense for the business. In the raw data, about 6.5% of May clients subscribed compared with 9.6% of November clients, so I expected November to score higher.

AI Use

I used Claude for most of the code in this project. It wrote the PyCaret and scikit-learn sections of discovery.py, the FastAPI app in main.py, and first drafts of parts of this README. I chose the dataset after Claude pointed out that my first choice, the Car Evaluation dataset, was synthetic and had no numeric features. I ran every script myself, took the screenshots, chose what to test in the prediction experiment, and checked the results against the data. I split it this way because most of the code is standard boilerplate, and I wanted to spend my time understanding the results instead of typing setup code.

One thing the AI left out was input checking in the API. During my experiment I typed "november" instead of "nov," and the API accepted it without any error. The model had never seen that value, so it quietly ignored the month and returned a misleading probability. I only caught it because the result looked off. A better version would limit each categorical field to the values found in the training data. I also checked the AI's interpretation of my experiment by calculating the actual subscribe rate for each month myself before writing it up.

Read it through and fix anything that isn't accurate to what you did. If you wrote or changed any code yourself, add that.