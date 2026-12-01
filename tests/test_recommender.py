import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from preprocessing import build_feature_transformer, clean_dataset
from recommender import HybridRecommender


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "Indian_Tourism_Dataset_1000.csv"


class HybridRecommenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = pd.read_csv(DATASET_PATH)
        cls.model = HybridRecommender(cls.source)

    def test_models_fit_unique_destinations_and_assign_clusters(self):
        self.assertEqual(len(self.model.destinations), 8)
        self.assertEqual(len(self.model.cluster_labels), 8)
        self.assertGreaterEqual(self.model.cluster_count, 2)
        self.assertTrue(set(self.model.cluster_labels).issubset(set(range(self.model.cluster_count))))
        self.assertFalse(np.isnan(self.model.feature_matrix).any())
        self.assertIsNotNone(self.model.content_matrix)

    def test_seeded_hybrid_uses_content_knn_and_excludes_seed(self):
        results = self.model.recommend(seed_destination="Manali")
        self.assertFalse(results.empty)
        self.assertNotIn("Manali", results["Destination_Name"].tolist())
        self.assertEqual(results["Destination_Name"].nunique(), len(results))
        for column in ("Content_Score", "KNN_Score", "Cluster_Match", "Rating_Score", "Hybrid_Score"):
            self.assertTrue(results[column].between(0, 1).all(), column)
        self.assertTrue(results["Hybrid_Score"].is_monotonic_decreasing)

    def test_budget_season_and_traveller_filters_are_applied(self):
        for budget in self.source["Budget_Category"].dropna().unique():
            results = self.model.recommend({"budget": budget})
            self.assertTrue(results["Budget_Category"].eq(budget).all())
            self.assertEqual(results["Destination_Name"].nunique(), len(results))

        winter = self.model.recommend({"season": "Winter"})
        self.assertTrue(winter["Best_Season"].eq("Winter").all())
        self.assertTrue(self.model.recommend({"season": "Summer"}).empty)

        for traveller in ("Family", "Couple", "Solo", "Friends", "Senior Citizen"):
            results = self.model.recommend({"traveller": traveller})
            self.assertFalse(results.empty, traveller)
            self.assertTrue(
                results["Suitable_For"].str.contains(traveller, case=False, na=False).all(),
                traveller,
            )

    def test_preference_and_category_filters_combine(self):
        results = self.model.recommend({"budget": "Low", "category": "Beach"})
        self.assertTrue(
            results["Budget_Category"].eq("Low").all()
            and results["Category"].eq("Beach").all()
        )
        self.assertEqual(results["Destination_Name"].nunique(), len(results))
        preference_results = self.model.recommend({"budget": "Low"})
        self.assertGreater(preference_results["Content_Score"].max(), 0)

    def test_requested_combinations_and_soft_fallback(self):
        exact_cases = (
            {
                "budget": "Low",
                "category": "Hill Station",
                "season": "Winter",
                "traveller": "Friends",
            },
            {
                "budget": "Medium",
                "category": "Historical",
                "season": "Winter",
                "traveller": "Family",
            },
        )
        for preferences in exact_cases:
            with self.subTest(preferences=preferences):
                results = self.model.recommend(preferences)
                self.assertFalse(results.empty)
                self.assertTrue(results["Budget_Category"].eq(preferences["budget"]).all())
                self.assertTrue(results["Category"].eq(preferences["category"]).all())
                self.assertTrue(results["Best_Season"].eq(preferences["season"]).all())
                self.assertTrue(
                    results["Suitable_For"]
                    .str.contains(preferences["traveller"], case=False, na=False)
                    .all()
                )
                self.assertEqual(results["Destination_Name"].nunique(), len(results))

        summer_preferences = {
            "budget": "High",
            "category": "Beach",
            "season": "Summer",
            "traveller": "Couple",
        }
        self.assertTrue(self.model._filter_candidates(summer_preferences).empty)
        fallback_results = self.model.recommend(summer_preferences)
        self.assertFalse(fallback_results.empty)
        self.assertEqual(
            fallback_results["Destination_Name"].nunique(),
            len(fallback_results),
        )
        self.assertGreater(fallback_results["Preference_Match_Score"].max(), 0)
        self.assertTrue(fallback_results["Preference_Match_Score"].is_monotonic_decreasing)
        self.assertTrue(fallback_results["Best_Season"].eq("Winter").all())

    def test_changing_only_budget_or_category_updates_matching_rows(self):
        low_budget = self.model.recommend({"budget": "Low"})
        high_budget = self.model.recommend({"budget": "High"})
        self.assertTrue(low_budget["Budget_Category"].eq("Low").all())
        self.assertTrue(high_budget["Budget_Category"].eq("High").all())
        self.assertFalse(low_budget.equals(high_budget))

        hill_stations = self.model.recommend({"category": "Hill Station"})
        beaches = self.model.recommend({"category": "Beach"})
        self.assertTrue(hill_stations["Category"].eq("Hill Station").all())
        self.assertTrue(beaches["Category"].eq("Beach").all())
        self.assertFalse(hill_stations.equals(beaches))

    def test_destination_lookup_and_insufficient_matches(self):
        self.assertEqual(
            self.model.destinations.iloc[self.model._destination_index("manali")]["Destination_Name"],
            "Manali",
        )
        with self.assertRaisesRegex(ValueError, "was not found"):
            self.model.recommend(seed_destination="not in the dataset")
        self.assertTrue(self.model.recommend({"budget": "not a budget"}).empty)
        self.assertTrue(
            self.model.recommend(seed_destination="Manali", limit=20).shape[0] <= 7
        )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            self.model.recommend(limit=0)

    def test_empty_and_malformed_datasets_fail_with_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            HybridRecommender(pd.DataFrame())
        with self.assertRaisesRegex(ValueError, "Destination_Name"):
            HybridRecommender(pd.DataFrame({"Rating": [4.0], "Budget": [100]}))
        with self.assertRaisesRegex(ValueError, "empty"):
            clean_dataset(pd.DataFrame({"Destination_Name": [None]}))

    def test_content_model_with_only_stop_words_reports_unavailable_content(self):
        records = pd.DataFrame(
            {
                "Destination_Name": ["A", "B", "C"],
                "Budget_Per_Person_INR": [1000, 2000, 3000],
                "Description": ["the", "and", "the"],
            }
        )
        model = HybridRecommender(records)
        self.assertIsNone(model.content_matrix)
        self.assertIn("empty vocabulary", model.content_error)
        self.assertEqual(len(model.recommend()), 3)

    def test_traveller_filter_falls_back_to_friendliness_flag_when_text_is_missing(self):
        records = pd.DataFrame(
            {
                "Destination_Name": ["A", "B", "C"],
                "Budget_Per_Person_INR": [1000, 2000, 3000],
                "Suitable_For": [None, "Couple", "Other"],
                "Family_Friendly": ["YES", "No", "No"],
            }
        )
        results = HybridRecommender(records).recommend({"traveller": "Family"})
        self.assertEqual(results["Destination_Name"].tolist(), ["A"])

    def test_invalid_preference_input_is_reported(self):
        with self.assertRaisesRegex(TypeError, "dictionary"):
            self.model.recommend(preferences=["Low"])
        with self.assertRaisesRegex(TypeError, "strings or None"):
            self.model.recommend(preferences={"budget": 1000})


class PreprocessingTests(unittest.TestCase):
    def test_missing_values_are_imputed_and_categorical_values_encoded(self):
        records = pd.DataFrame(
            {
                "Destination_Name": ["A", "B", "C", "D"],
                "Budget_Per_Person_INR": [1000, None, 3000, 4000],
                "Best_Season": ["Winter", "Summer", None, "Winter"],
                "Category": ["Beach", "Forest", "Beach", "Fort"],
            }
        )
        cleaned = clean_dataset(records)
        _, matrix, numeric_features, categorical_features = build_feature_transformer(cleaned)
        self.assertIn("Budget_Per_Person_INR", numeric_features)
        self.assertIn("Best_Season", categorical_features)
        self.assertIn("Category", categorical_features)
        self.assertEqual(matrix.shape[0], 4)
        self.assertFalse(np.isnan(matrix).any())


class StreamlitIntegrationTests(unittest.TestCase):
    def test_existing_pages_search_filters_and_seeded_recommendations(self):
        app_path = PROJECT_ROOT / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=45).run()
        pages = ("Home", "Recommender", "Analytics", "Dataset", "Models", "About", "Search", "Favorites")

        for page in pages:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception, f"{page}: {[item.message for item in app.exception]}")

        # Set sidebar filters before navigating to the Recommender page.
        app.sidebar.selectbox(key="sidebar_budget").set_value("Low").run()
        app.sidebar.selectbox(key="sidebar_category").set_value("Hill Station").run()
        app.sidebar.selectbox(key="sidebar_season").set_value("Winter").run()
        app.sidebar.selectbox(key="sidebar_traveller").set_value("Friends").run()
        app.sidebar.radio[0].set_value("Recommender").run()
        self.assertIn("Amritsar", [item.value for item in app.subheader])
        self.assertIn("Goa Beaches", [item.value for item in app.subheader])
        self.assertTrue(any("Hybrid relevance" in item.value for item in app.caption))

        initial_recommendations = [
            item.value
            for item in app.subheader
            if item.value not in ("Recommended destinations",)
        ]
        app.sidebar.selectbox(key="sidebar_budget").set_value("Medium").run()
        budget_changed_recommendations = [
            item.value
            for item in app.subheader
            if item.value not in ("Recommended destinations",)
        ]
        self.assertNotEqual(initial_recommendations, budget_changed_recommendations)
        self.assertEqual(set(initial_recommendations), set(budget_changed_recommendations))

        app.sidebar.selectbox(key="sidebar_category").set_value("Beach").run()
        category_changed_recommendations = [
            item.value
            for item in app.subheader
            if item.value not in ("Recommended destinations",)
        ]
        self.assertNotEqual(budget_changed_recommendations, category_changed_recommendations)

        app.selectbox[0].set_value("Manali").run()
        app.sidebar.selectbox(key="sidebar_budget").set_value("High").run()
        app.sidebar.selectbox(key="sidebar_season").set_value("Summer").run()
        app.sidebar.selectbox(key="sidebar_traveller").set_value("Couple").run()
        fallback_headings = [
            item.value
            for item in app.subheader
            if item.value not in ("Recommended destinations",)
        ]
        self.assertTrue(fallback_headings)
        self.assertNotIn("Manali", fallback_headings)
        self.assertEqual(
            len(fallback_headings),
            len(set(fallback_headings)),
        )
        visible_captions = "\n".join(item.value for item in app.caption)
        self.assertNotIn(
            "8 unique destinations · ranked by normalized recommendation signals",
            visible_captions,
        )
        self.assertNotIn(
            "The hybrid score combines bounded content similarity, scaled KNN proximity, "
            "cluster affinity (when a seed is selected), and normalized rating.",
            visible_captions,
        )

        self.assertFalse(app.exception)

        app.sidebar.radio[0].set_value("Search").run()
        app.text_input(key="search_input").set_value("Manali")
        app.form_submit_button[0].click().run()
        self.assertIn("Destination found.", [item.value for item in app.success])
        app.button(key="search_save_favorite").click().run()
        self.assertIn("Manali", app.session_state["favorites"])
        app.sidebar.radio[0].set_value("Favorites").run()
        self.assertIn("Manali", [item.value for item in app.subheader])


if __name__ == "__main__":
    unittest.main()
