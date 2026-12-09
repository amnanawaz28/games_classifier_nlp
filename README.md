# Steam Game Genre Classifier

Multiclass NLP text classification: predicts a Steam game's **genre** from its **description**.

**Live app:** <(https://gamesclassifiernlp-2vnwvggvahcqv8ubkle8oo.streamlit.app/)>

**Student:** Amna Nawaz (FA24-BBD-015) | **Course:** Natural Language Processing | **Instructor:** Prof Samawal

## Dataset
- Steam Games Dataset (`games.csv`, 125,855 games) by FronkonGames
- Link: https://huggingface.co/datasets/FronkonGames/steam-games-dataset
- Not included in this repo (file is 401 MB)

## Classes (7)
Action, Adventure, Casual, Racing, RPG, Simulation, Strategy

Only games with exactly one real genre tag were kept (tags such as Indie, Free To Play, Early Access and Massively Multiplayer were ignored). After removing missing and duplicate descriptions and capping large classes at 1500, **9,432 samples** remained (Racing has 432).

## Pipeline
1. **Preprocessing:** lowercase, keep letters only, remove stopwords, lemmatize
2. **Features:** TF-IDF, unigrams + bigrams, 5000 features
3. **Split:** 80% train / 20% test, stratified (`random_state=42`)
4. **Models:** Logistic Regression, Multinomial Naive Bayes, Linear SVM

## Results (test set, 1887 samples)
| Model | Accuracy | F1 (weighted) | F1 (macro) |
|---|---|---|---|
| **Logistic Regression** | **0.7175** | **0.7194** | **0.7388** |
| Linear SVM | 0.6985 | 0.6997 | 0.7179 |
| Multinomial Naive Bayes | 0.6974 | 0.6985 | 0.7113 |

Logistic Regression was selected because it is the most accurate and gives the probability scores shown in the app. Casual, Adventure and Simulation are the hardest genres because their descriptions overlap with other genres.

## Files
| File | Purpose |
|---|---|
| `NLP_FINAL_PROJECT_Steam_Games.ipynb` | Full training and evaluation notebook |
| `app.py` | Streamlit web app |
| `model.pkl` | Trained Logistic Regression model |
| `vectorizer.pkl` | Fitted TF-IDF vectorizer |
| `requirements.txt` | Python dependencies |

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Limitations and future work
- Only single-genre games were used; a multi-label model would handle real multi-genre games.
- Racing has few samples compared with other classes.
- Future work: transformer models (e.g. BERT) and more genres.
