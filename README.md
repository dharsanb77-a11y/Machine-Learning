# NeighborPick — KNN Content Recommendation System (Streamlit)

A clean, modular, deployment-ready Streamlit frontend for your existing K-Nearest Neighbors (`KNeighborsClassifier`) recommendation notebook and `content_recommendation.csv` dataset.

## Project Structure

```text
streamlit_app/
├── .streamlit/
│   └── config.toml                # Theme and server defaults for Streamlit Community Cloud
├── app.py                         # Main Streamlit interface (Recommend, Model Metrics, Dataset)
├── data_loader.py                 # Safe CSV loading, validation, popularity_score & MinMaxScaler
├── ml_model.py                    # Preserved KNN training, K=1..20 tuning, and prediction logic
├── content_recommendation.csv     # Primary dataset (100 rows, 10 columns)
├── requirements.txt               # Python dependencies
└── README.md                      # Setup and deployment instructions
```

## Preserved ML Logic

The underlying algorithm matches `RecommendationSystem_3cf67be7.ipynb` step for step:

1. **Popularity Score & Scaling**:
   `0.20 * views + 0.30 * likes + 0.15 * shares + 0.20 * reposts + 0.15 * comments`, scaled with `MinMaxScaler()`.
2. **One-Hot Feature Matrix**:
   `pd.get_dummies(content[["title", "content_type", "subcategory"]], columns=["title", "content_type", "subcategory"])`.
3. **Train / Test Split & Tuning**:
   `train_test_split(X, Y, test_size=0.5, random_state=3)` evaluated with `KNeighborsClassifier(n_neighbors=i)` for `i` in `1..20` (`Best K = 3`, `Best Accuracy = 0.88`).
4. **Prediction & Neighbor Retrieval**:
   User input is one-hot encoded and reindexed to `X.columns` with `fill_value=0`. `model.predict(df)` predicts the category and `model.kneighbors(df)` returns the nearest training records.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push the contents of this folder (`app.py`, `data_loader.py`, `ml_model.py`, `content_recommendation.csv`, `requirements.txt`, and `.streamlit/config.toml`) to a GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py` (or `streamlit_app/app.py` if kept inside a subfolder).
4. Click **Deploy**.
