"""K-Nearest Neighbors training, tuning, and recommendation logic.

Preserves the exact ML workflow from RecommendationSystem_3cf67be7.ipynb:
    X = pd.get_dummies(
        content[["title", "content_type", "subcategory"]],
        columns=["title", "content_type", "subcategory"],
    )
    Y = content["category"]
    trainX, testX, trainY, testY = train_test_split(X, Y, test_size=0.5, random_state=3)
    for i in range(1, 21):
        model = KNeighborsClassifier(n_neighbors=i)
        model.fit(trainX, trainY)
        prediction = model.predict(testX)
        accuracy = accuracy_score(testY, prediction)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


FEATURE_COLUMNS = ["title", "content_type", "subcategory"]


class RecommendationInputError(Exception):
    """Raised when user inputs for recommendation are missing or invalid."""


@dataclass
class KNNModelBundle:
    """Container for the trained KNN artifacts and evaluation results."""

    content: pd.DataFrame
    feature_columns: pd.Index
    train_x: pd.DataFrame
    test_x: pd.DataFrame
    train_y: pd.Series
    test_y: pd.Series
    train_content: pd.DataFrame
    k_scores: List[Tuple[int, float]]
    best_k: int
    best_accuracy: float
    known_content_types: List[str]
    known_subcategories: List[str]
    known_categories: List[str]
    max_k: int


@dataclass
class RecommendationItem:
    """Single recommended item returned by model.kneighbors(df)."""

    rank: int
    content_id: int
    title: str
    content_type: str
    category: str
    subcategory: str
    distance: float
    views: int
    likes: int
    comments: int
    shares: int
    reposts: int
    popularity_score: float
    match_reason: str


@dataclass
class RecommendationResult:
    """Full output of a single KNN prediction and neighbor lookup."""

    predicted_category: str
    selected_k: int
    recommendations: List[RecommendationItem]
    vote_breakdown: Dict[str, int]
    warnings: List[str]


def train_knn_pipeline(
    content: pd.DataFrame,
    test_size: float = 0.5,
    random_state: int = 3,
    k_upper_bound: int = 20,
) -> KNNModelBundle:
    """Build one-hot features, split train/test, and evaluate K from 1..k_upper_bound."""
    X = pd.get_dummies(content[FEATURE_COLUMNS], columns=FEATURE_COLUMNS)
    Y = content["category"]

    train_x, test_x, train_y, test_y = train_test_split(
        X, Y, test_size=test_size, random_state=random_state
    )

    max_k = max(1, min(k_upper_bound, len(train_x)))
    k_scores: List[Tuple[int, float]] = []
    best_k = 1
    best_accuracy = -1.0

    for i in range(1, max_k + 1):
        model = KNeighborsClassifier(n_neighbors=i)
        model.fit(train_x, train_y)
        prediction = model.predict(test_x)
        accuracy = float(accuracy_score(test_y, prediction))
        k_scores.append((i, accuracy))
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_k = i

    train_content = content.iloc[train_x.index].reset_index(drop=True)

    return KNNModelBundle(
        content=content,
        feature_columns=X.columns,
        train_x=train_x,
        test_x=test_x,
        train_y=train_y,
        test_y=test_y,
        train_content=train_content,
        k_scores=k_scores,
        best_k=best_k,
        best_accuracy=best_accuracy,
        known_content_types=sorted(content["content_type"].unique().tolist()),
        known_subcategories=sorted(content["subcategory"].unique().tolist()),
        known_categories=sorted(content["category"].unique().tolist()),
        max_k=max_k,
    )


def _describe_match(
    query_type: str,
    query_sub: str,
    neighbor_type: str,
    neighbor_sub: str,
    query_title: str,
    neighbor_title: str,
) -> str:
    matches = []
    if query_title.lower() == neighbor_title.lower():
        matches.append("Title")
    if query_type.lower() == neighbor_type.lower():
        matches.append("Content Type")
    if query_sub.lower() == neighbor_sub.lower():
        matches.append("Subcategory")

    if not matches:
        return "Nearest fallback neighbor"
    return "Matches " + " & ".join(matches)


def predict_and_recommend(
    bundle: KNNModelBundle,
    title: str,
    content_type: str,
    subcategory: str,
    k: Optional[int] = None,
) -> RecommendationResult:
    """Predict category and retrieve K nearest content items using the exact KNN model."""
    clean_title = (title or "").strip()
    clean_type = (content_type or "").strip()
    clean_sub = (subcategory or "").strip()

    if not clean_title:
        raise RecommendationInputError("Please enter a content title before requesting recommendations.")
    if not clean_type:
        raise RecommendationInputError("Please enter or select a content type (for example: Tutorial, Vlog, Short Video).")
    if not clean_sub:
        raise RecommendationInputError("Please enter or select a subcategory (for example: AI, Programming, Tamil Comedy).")

    selected_k = bundle.best_k if k is None else int(k)
    if selected_k < 1 or selected_k > len(bundle.train_x):
        raise RecommendationInputError(
            f"Number of neighbors (K) must be between 1 and {len(bundle.train_x)}."
        )

    warnings: List[str] = []
    type_lower_set = {item.lower(): item for item in bundle.known_content_types}
    sub_lower_set = {item.lower(): item for item in bundle.known_subcategories}

    # Preserve exact casing when the user types a known value in different case
    matched_type = type_lower_set.get(clean_type.lower())
    matched_sub = sub_lower_set.get(clean_sub.lower())

    if matched_type is not None:
        clean_type = matched_type
    else:
        warnings.append(
            f"Content type '{clean_type}' was not found in the dataset vocabulary, so its one-hot feature column will be all zeros."
        )

    if matched_sub is not None:
        clean_sub = matched_sub
    else:
        warnings.append(
            f"Subcategory '{clean_sub}' was not found in the dataset vocabulary, so its one-hot feature column will be all zeros."
        )

    # Exact model instantiation & input encoding from the notebook
    model = KNeighborsClassifier(n_neighbors=selected_k)
    model.fit(bundle.train_x, bundle.train_y)

    query_df = pd.DataFrame(
        [{"title": clean_title, "content_type": clean_type, "subcategory": clean_sub}]
    )
    query_df = pd.get_dummies(query_df, columns=FEATURE_COLUMNS)
    query_df = query_df.reindex(columns=bundle.feature_columns, fill_value=0)

    distances, indices = model.kneighbors(query_df)
    predicted_category = str(model.predict(query_df)[0])

    recommendations: List[RecommendationItem] = []
    vote_breakdown: Dict[str, int] = {}

    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        row = bundle.train_content.iloc[int(idx)]
        cat = str(row["category"])
        vote_breakdown[cat] = vote_breakdown.get(cat, 0) + 1
        recommendations.append(
            RecommendationItem(
                rank=rank,
                content_id=int(row["content_id"]),
                title=str(row["title"]),
                content_type=str(row["content_type"]),
                category=cat,
                subcategory=str(row["subcategory"]),
                distance=float(dist),
                views=int(row["views"]),
                likes=int(row["likes"]),
                comments=int(row["comments"]),
                shares=int(row["shares"]),
                reposts=int(row["reposts"]),
                popularity_score=float(row["popularity_score"]),
                match_reason=_describe_match(
                    clean_type,
                    clean_sub,
                    str(row["content_type"]),
                    str(row["subcategory"]),
                    clean_title,
                    str(row["title"]),
                ),
            )
        )

    sorted_votes = dict(
        sorted(vote_breakdown.items(), key=lambda item: (-item[1], item[0]))
    )

    return RecommendationResult(
        predicted_category=predicted_category,
        selected_k=selected_k,
        recommendations=recommendations,
        vote_breakdown=sorted_votes,
        warnings=warnings,
    )
