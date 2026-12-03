# Turkish-English Code-Switched Sarcasm Detection

## Reproduction
Extract the original competition ZIP into a local data directory. Do not publish restricted data. Tested environment: Python 3.13.5.
```
pip install -r requirements.txt
python train_models.py --data path/to/data --output results
```
The script uses an 80/20 stratified split (seed 42) for development, fits TF-IDF features only on the training fold, and refits on all 640 labeled examples before producing predictions for 160 test items.

## Run IDs
- run1: Word and character TF-IDF + balanced Logistic Regression (C=2, max_iter=1000).
- run2: Same features + MLP (32 hidden neurons, alpha=0.01, learning rate=0.002, batch size=64, max_iter=35, balanced sample weights).

Features combine platform, language mix, parent comment and reply. Word n-grams 1–2 and character n-grams 3–5, minimum document frequency 2, feature caps 8000 and 10000 respectively. Sublinear TF enabled. Seed 42.

## Development results
| Approach | Macro-F1 | Accuracy |
|---|---:|---:|
| Majority | 0.301994 | 0.828125 |
| run1 | 0.292035 | 0.773438 |
| run2 | 0.312593 | 0.773438 |

Only six training examples are sarcastic; the validation fold contains one. MLP hit the iteration limit without convergence. The official Kaggle metric and host baseline scores have not been verified. No leaderboard scores are included. The included script reproduces the model settings used for the runs. Code generated with ChatGPT assistance.
