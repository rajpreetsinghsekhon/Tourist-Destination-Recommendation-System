"""Content, nearest-neighbour, and cluster-based tourist recommendations."""

import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

from preprocessing import build_feature_transformer, clean_dataset


class HybridRecommender:
    """Fit destination models once and combine their calibrated signals."""

    def __init__(self, dataframe):
        cleaned = clean_dataset(dataframe)
        if "Destination_Name" not in cleaned.columns:
            raise ValueError("The tourism dataset must contain a Destination_Name column.")

        cleaned["Destination_Name"] = cleaned["Destination_Name"].astype("string").str.strip()
        cleaned = cleaned[cleaned["Destination_Name"].notna() & cleaned["Destination_Name"].ne("")]
        if cleaned.empty:
            raise ValueError("The tourism dataset has no named destinations.")

        cleaned["_destination_key"] = cleaned["Destination_Name"].str.casefold()
        if "Rating" in cleaned.columns:
            cleaned["_model_rating"] = pd.to_numeric(cleaned["Rating"], errors="coerce")
            cleaned = cleaned.sort_values(
                "_model_rating", ascending=False, na_position="last", kind="stable"
            )
        self.source_records = cleaned.copy()
        self.destinations = (
            cleaned.drop_duplicates("_destination_key", keep="first")
            .drop(columns=["_destination_key", "_model_rating"], errors="ignore")
            .reset_index(drop=True)
        )
        if self.destinations.empty:
            raise ValueError("No unique destinations are available for model fitting.")

        (
            self.feature_transformer,
            self.feature_matrix,
            self.numeric_features,
            self.categorical_features,
        ) = build_feature_transformer(self.destinations)

        self.nearest_neighbors = NearestNeighbors(metric="euclidean", algorithm="brute")
        self.nearest_neighbors.fit(self.feature_matrix)
        self.cluster_labels, self.cluster_count, self.silhouette = self._fit_clusters()

        self.content_columns = self._content_columns()
        self.vectorizer = None
        self.content_matrix = None
        self.content_error = None
        if self.content_columns:
            documents = self._content_documents()
            if any(document.strip() for document in documents):
                self.vectorizer = CountVectorizer(max_features=5000, stop_words="english")
                try:
                    self.content_matrix = self.vectorizer.fit_transform(documents)
                except ValueError as error:
                    self.vectorizer = None
                    self.content_error = str(error)

    def _fit_clusters(self):
        row_count = len(self.destinations)
        if row_count < 3:
            return np.zeros(row_count, dtype=int), 1, None

        best_labels = None
        best_score = None
        best_count = None
        for cluster_count in range(2, min(6, row_count - 1) + 1):
            model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
            labels = model.fit_predict(self.feature_matrix)
            if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= row_count:
                continue
            score = float(silhouette_score(self.feature_matrix, labels))
            if not np.isfinite(score):
                continue
            if best_score is None or score > best_score:
                best_labels = labels
                best_score = score
                best_count = cluster_count

        if best_labels is None:
            return np.zeros(row_count, dtype=int), 1, None
        return best_labels, best_count, best_score

    def _content_columns(self):
        excluded = {
            "destination_name",
            "destination_id",
            "image_url",
            "latitude",
            "longitude",
        }
        return [
            column
            for column in self.destinations.columns
            if column.casefold() not in excluded
            and not column.casefold().endswith("_url")
            and (
                pd.api.types.is_object_dtype(self.destinations[column])
                or pd.api.types.is_string_dtype(self.destinations[column])
                or isinstance(self.destinations[column].dtype, pd.CategoricalDtype)
            )
        ]

    def _content_documents(self):
        return (
            self.destinations[self.content_columns]
            .fillna("")
            .astype(str)
            .agg(" ".join, axis=1)
            .tolist()
        )

    def _destination_index(self, destination_name):
        if destination_name is None:
            return None
        query = str(destination_name).strip().casefold()
        matches = self.destinations["Destination_Name"].str.casefold() == query
        positions = np.flatnonzero(matches.to_numpy())
        if not len(positions):
            raise ValueError(f"Destination '{destination_name}' was not found.")
        return int(positions[0])

    def _content_scores(self, seed_index, preferences):
        if self.vectorizer is None or self.content_matrix is None:
            return np.zeros(len(self.destinations), dtype=float)
        if seed_index is not None:
            query_matrix = self.content_matrix[seed_index]
        else:
            query = " ".join(
                f"{key} {value}"
                for key, value in preferences.items()
                if value is not None
                and str(value).strip()
                and str(value).strip().casefold() != "any"
            )
            if not query.strip():
                return np.zeros(len(self.destinations), dtype=float)
            query_matrix = self.vectorizer.transform([query])
        return cosine_similarity(query_matrix, self.content_matrix).ravel()

    def _knn_scores(self, seed_index):
        if seed_index is None or len(self.destinations) < 2:
            return np.zeros(len(self.destinations), dtype=float)
        distances, indices = self.nearest_neighbors.kneighbors(
            self.feature_matrix[seed_index : seed_index + 1],
            n_neighbors=len(self.destinations),
        )
        neighbor_distances = distances[0]
        neighbor_indices = indices[0]
        keep = neighbor_indices != seed_index
        neighbor_indices = neighbor_indices[keep]
        neighbor_distances = neighbor_distances[keep]
        if not len(neighbor_indices):
            return np.zeros(len(self.destinations), dtype=float)
        max_distance = float(neighbor_distances.max())
        normalized = (
            1.0 - neighbor_distances / max_distance
            if max_distance > 0
            else np.ones_like(neighbor_distances)
        )
        scores = np.zeros(len(self.destinations), dtype=float)
        scores[neighbor_indices] = normalized
        return scores

    @staticmethod
    def _rating_scores(records):
        if "Rating" not in records.columns:
            return np.zeros(len(records), dtype=float)
        ratings = pd.to_numeric(records["Rating"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(ratings)
        scores = np.zeros(len(records), dtype=float)
        if valid.any():
            low, high = ratings[valid].min(), ratings[valid].max()
            scores[valid] = (ratings[valid] - low) / (high - low) if high > low else 0.5
        return scores

    @staticmethod
    def _matches_traveller(records, traveller):
        friendly_column = {
            "family": "Family_Friendly",
            "couple": "Couple_Friendly",
            "solo": "Solo_Friendly",
            "friends": "Friends_Friendly",
            "senior citizen": "Senior_Citizen_Friendly",
        }.get(str(traveller).casefold())
        if "Suitable_For" in records.columns:
            suitable_for = records["Suitable_For"].astype("string")
            matches = suitable_for.str.contains(
                re.escape(str(traveller)), case=False, na=False
            )
            if friendly_column in records.columns:
                missing = suitable_for.isna() | suitable_for.str.strip().eq("")
                friendly = records[friendly_column].astype("string").str.casefold().isin(
                    ["yes", "y", "true", "1"]
                )
                matches = matches | (missing & friendly)
            return matches
        if friendly_column not in records.columns:
            return pd.Series(False, index=records.index)
        return records[friendly_column].astype("string").str.casefold().isin(["yes", "y", "true", "1"])

    def _preference_match_masks(self, records, preferences):
        masks = {}
        for preference, column in (
            ("budget", "Budget_Category"),
            ("category", "Category"),
            ("season", "Best_Season"),
        ):
            value = preferences.get(preference)
            if value and str(value).strip().casefold() != "any":
                if column in records.columns:
                    masks[preference] = (
                        records[column].astype("string").str.strip().str.casefold()
                        == str(value).strip().casefold()
                    )
                else:
                    masks[preference] = pd.Series(False, index=records.index)

        traveller = preferences.get("traveller")
        if traveller and str(traveller).strip().casefold() != "any":
            masks["traveller"] = self._matches_traveller(records, traveller)
        return masks

    def _filter_candidates(self, preferences):
        records = self.source_records.copy()
        match_masks = self._preference_match_masks(records, preferences)
        if match_masks:
            combined_mask = pd.Series(True, index=records.index)
            for mask in match_masks.values():
                combined_mask &= mask
            records = records.loc[combined_mask]
        records = records.drop_duplicates("_destination_key", keep="first")
        return records.drop(columns=["_destination_key", "_model_rating"], errors="ignore")

    def _fallback_candidates(self, preferences, seed_name=None):
        records = self.source_records.copy()
        if seed_name is not None:
            records = records[
                records["Destination_Name"].str.casefold() != str(seed_name).casefold()
            ]
        match_masks = self._preference_match_masks(records, preferences)
        if not match_masks or records.empty:
            return records.iloc[0:0].drop(
                columns=["_destination_key", "_model_rating"], errors="ignore"
            )

        match_score = sum(mask.astype(float) for mask in match_masks.values()) / len(match_masks)
        records["Preference_Match_Score"] = match_score
        records = records[records["Preference_Match_Score"] > 0]
        sort_columns = ["Preference_Match_Score"]
        if "_model_rating" in records.columns:
            sort_columns.append("_model_rating")
        records = records.sort_values(
            sort_columns,
            ascending=[False] * len(sort_columns),
            na_position="last",
            kind="stable",
        )
        records = records.drop_duplicates("_destination_key", keep="first")
        return records.drop(columns=["_destination_key", "_model_rating"], errors="ignore")

    def recommend(self, preferences=None, seed_destination=None, limit=20):
        """Return unique recommendations with bounded component and hybrid scores."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("Recommendation limit must be a positive integer.")
        if preferences is None:
            preferences = {}
        if not isinstance(preferences, dict):
            raise TypeError("Recommendation preferences must be provided as a dictionary.")
        if any(not isinstance(key, str) for key in preferences):
            raise TypeError("Recommendation preference names must be strings.")
        if any(value is not None and not isinstance(value, str) for value in preferences.values()):
            raise TypeError("Recommendation preference values must be strings or None.")
        seed_index = self._destination_index(seed_destination)
        candidates = self._filter_candidates(preferences).copy()
        seed_name = None
        if seed_index is not None:
            seed_name = self.destinations.iloc[seed_index]["Destination_Name"]
            candidates = candidates[
                candidates["Destination_Name"].str.casefold() != str(seed_name).casefold()
            ]
        used_fallback = candidates.empty
        if used_fallback:
            candidates = self._fallback_candidates(preferences, seed_name=seed_name)
        if candidates.empty:
            return candidates.assign(
                Content_Score=pd.Series(dtype=float),
                KNN_Score=pd.Series(dtype=float),
                Cluster_Match=pd.Series(dtype=float),
                Rating_Score=pd.Series(dtype=float),
                Hybrid_Score=pd.Series(dtype=float),
                Discovery_Group=pd.Series(dtype=int),
                Preference_Match_Score=pd.Series(dtype=float),
            )

        content_scores = self._content_scores(seed_index, preferences)
        knn_scores = self._knn_scores(seed_index)
        cluster_scores = np.zeros(len(self.destinations), dtype=float)
        if seed_index is not None and self.cluster_count > 1:
            cluster_scores = (self.cluster_labels == self.cluster_labels[seed_index]).astype(float)

        index_by_name = {
            name.casefold(): index
            for index, name in enumerate(self.destinations["Destination_Name"].astype(str))
        }
        candidate_indices = np.array(
            [index_by_name[name.casefold()] for name in candidates["Destination_Name"].astype(str)]
        )
        rating_scores = self._rating_scores(candidates)
        preference_match_scores = (
            candidates["Preference_Match_Score"].to_numpy(dtype=float)
            if "Preference_Match_Score" in candidates.columns
            else np.ones(len(candidates), dtype=float)
        )
        candidate_content = content_scores[candidate_indices]
        candidate_knn = knn_scores[candidate_indices]
        candidate_clusters = cluster_scores[candidate_indices]

        if seed_index is None:
            components = [(candidate_content, 0.55), (rating_scores, 0.45)]
            if not np.any(candidate_content):
                components = [(rating_scores, 1.0)]
        else:
            components = [
                (candidate_content, 0.30),
                (candidate_knn, 0.30),
                (rating_scores, 0.25),
            ]
            if self.cluster_count > 1:
                components.append((candidate_clusters, 0.15))
            if self.vectorizer is None:
                components = [(candidate_knn, 0.40), (rating_scores, 0.35)]
                if self.cluster_count > 1:
                    components.append((candidate_clusters, 0.25))

        available_weights = sum(weight for _, weight in components)
        hybrid_scores = sum(values * weight for values, weight in components) / available_weights
        candidates["Content_Score"] = candidate_content
        candidates["KNN_Score"] = candidate_knn
        candidates["Cluster_Match"] = candidate_clusters
        candidates["Rating_Score"] = rating_scores
        candidates["Hybrid_Score"] = hybrid_scores
        candidates["Discovery_Group"] = self.cluster_labels[candidate_indices] + 1
        candidates["Preference_Match_Score"] = preference_match_scores

        candidates = candidates.drop_duplicates("Destination_Name", keep="first")
        sort_columns = ["Hybrid_Score", "Rating_Score", "Destination_Name"]
        sort_ascending = [False, False, True]
        if used_fallback:
            sort_columns.insert(0, "Preference_Match_Score")
            sort_ascending.insert(0, False)
        return candidates.sort_values(
            sort_columns,
            ascending=sort_ascending,
            kind="stable",
        ).head(limit)

    def cluster_profiles(self):
        """Summarize groups using the fitted data's actual categories and features."""
        records = self.destinations.copy()
        records["Discovery_Group"] = self.cluster_labels + 1
        profiles = []
        category_columns = [
            column
            for column in ("Category", "Budget_Category", "Best_Season", "Suitable_For")
            if column in records.columns
        ]
        for group, members in records.groupby("Discovery_Group", sort=True):
            profile = {
                "Discovery group": int(group),
                "Unique destinations": int(len(members)),
            }
            for column in category_columns:
                mode = members[column].dropna().mode()
                if not mode.empty:
                    profile[f"Most common {column}"] = mode.iloc[0]
            for column in self.numeric_features:
                values = pd.to_numeric(members[column], errors="coerce")
                if values.notna().any():
                    profile[f"Mean {column}"] = round(float(values.mean()), 2)
            profiles.append(profile)
        return pd.DataFrame(profiles)
