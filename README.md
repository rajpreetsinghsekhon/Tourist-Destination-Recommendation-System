## Tourist Destination Recommendation System

## Project Description

Indian Tourism Explorer is a data science and machine learning project developed to help users discover suitable tourist destinations across India based on their travel preferences.

The application analyzes tourism-related attributes such as budget, destination category, best travel season, traveller type, destination ratings, and other destination characteristics to generate personalized tourist destination recommendations.

Built using Python and Streamlit, the application provides an interactive dashboard where users can search for destinations, explore tourism data, view analytics, save favourite destinations, and receive personalized recommendations through a hybrid recommendation system.

The recommendation system combines Content-Based Filtering, K-Nearest Neighbors (KNN), and K-Means Clustering with destination ratings to identify relevant destinations and rank recommendations according to user preferences.

The application also integrates Google Maps links to help users view the geographical locations of recommended destinations.

---

## Problem Statement

Planning a trip often requires searching multiple websites to compare destinations based on budget, travel season, destination type, and traveller preferences. This process can be time-consuming and confusing.

The objective of this project is to simplify travel planning by:

- Recommending tourist destinations based on user preferences using machine learning techniques.
- Displaying detailed information about tourist destinations.
- Helping users make informed travel decisions using data analytics and recommendation techniques.
- Identifying similar destinations using Content-Based Filtering and KNN.
- Grouping destinations according to their characteristics using K-Means Clustering.
- Providing geographical location links through Google Maps.
- Offering an interactive and user-friendly web application.

---

## Features

### 1. Streamlit Dashboard

The application provides a dashboard with a sidebar titled **Indian Tourism Explorer**.

The sidebar contains the following navigation sections:

- **Home:** Introduction and overview of the application.
- **Recommender:** Generate personalized tourist destination recommendations using the hybrid recommendation system.
- **Analytics:** Explore tourism data through interactive visualizations.
- **Dataset:** Browse the original tourism dataset.
- **Models:** Explore information about the recommendation models and their methodology.
- **About:** View project information and details.
- **Search:** Search for tourist destinations and explore their information.
- **Favourite:** Access saved favourite destinations.

### 2. Recommendation Filters

The sidebar includes a dedicated **Recommendation Filters** section that allows users to refine destination recommendations according to their preferences.

The filters include:

- **Budget Category:** Select destinations according to the preferred budget.
- **Destination Category:** Filter destinations by tourism category.
- **Best Travel Season:** Choose destinations suitable for the preferred travel season.
- **Traveller Type:** Find destinations based on traveller suitability, such as family or adventure travel, where supported by the dataset.

The selected preferences are passed to the recommendation system to identify and rank relevant destinations. The results on the Recommender page update according to the selected options.

### 3. Destination Search

- Search for tourist destinations by name.
- Explore destination information using the available dataset.
- View details about a selected destination.

### 4. Personalized Recommendations

The recommendation system suggests tourist destinations based on the user's selected preferences and the available destination data.

The recommendation parameters include:

- Budget Category
- Destination Category
- Best Travel Season
- Traveller Type

<<<<<<< HEAD
The live recommender retains these filters as hard constraints and adds four complementary signals:

1. **Content-based filtering:** `CountVectorizer` represents available descriptive destination fields and cosine similarity compares a selected destination or preference query.
2. **KNN retrieval:** Scikit-learn `NearestNeighbors` uses median-imputed, standardized numeric travel attributes and one-hot encoded categorical attributes. The selected destination is excluded from its own results.
3. **K-Means discovery groups:** Scikit-learn `KMeans` groups destinations from the same preprocessed features. The cluster count is selected by the best valid silhouette score among 2–6 clusters. Cluster summaries show the dataset's actual category values and numeric feature means; clusters are for exploration, not a claim of improved prediction accuracy.
4. **Hybrid ranking:** component signals are bounded to 0–1 before combination. With a selected seed, weights are 0.30 content similarity, 0.30 KNN proximity, 0.25 normalized rating, and 0.15 same-cluster membership. Without a seed, content preference similarity and rating receive weights of 0.55 and 0.45; rating alone is used if no text preference is available. The selected sidebar filters always apply first.

The notebook's original `CountVectorizer` and cosine-similarity prototype is preserved and its approach is now integrated into the live application. Dataset cleaning, preprocessing, model fitting, retrieval, clustering, and ranking are implemented in `preprocessing.py` and `recommender.py`. The fitted app model is cached between Streamlit interactions.

**Dataset limitation:** the checked-in CSV has 1,000 source rows but only 8 distinct `Destination_Name` values. Rows repeat those names with differing attributes. Models use one highest-rated available row per destination name and recommendations remove duplicate names; the system does not fabricate additional destinations.
=======
The system uses a hybrid recommendation approach that combines content similarity, KNN-based proximity, cluster affinity when a seed destination is selected, and normalized destination ratings to rank relevant recommendations.

Content-Based Filtering uses `CountVectorizer` to convert destination-related text into numerical features and cosine similarity to measure content similarity. KNN identifies destinations that are close to one another in the selected feature space, while K-Means Clustering groups destinations according to their characteristics. These signals are combined with destination ratings to produce the final recommendation ranking.
>>>>>>> bdebc2162c130eee4d5bd3b6fbe23af249a0fa6f

### 5. Google Maps Integration

The application provides a Google Maps link for recommended destinations so users can explore their geographical locations.

Using destination location information, users can:

- Open a destination's location in Google Maps.
- View the destination's geographical position.
- Explore the surrounding area and nearby places through Google Maps.
- Use the map to support further travel planning.

The dataset includes `Latitude` and `Longitude` fields that can support location-based mapping when these coordinates are used by the application.

### 6. Interactive Data Analytics

The analytics dashboard provides visual insights into the tourism dataset, including:

- State-wise Average Tourism Rating
- Recommended Months Distribution
- Rating Distribution
- Budget Analysis
- Other available tourism-related visualizations

The displayed analytics depend on the visualizations implemented in the application.

### 7. Destination Information

The application can display the following destination attributes when available:

- Destination Name
- State
- City
- Rating
- Budget Category
- Budget Per Person
- Category
- Best Season
- Suitable For
- Adventure Level
- Food Cost Per Day
- Shopping Score
- Accessibility
- Ideal Duration
- Latitude
- Longitude
- Description

### 8. Favourite Destinations

The Favourite section allows users to access destinations saved through the application's favourite functionality.

### 9. Dataset Exploration

The Dataset section allows users to inspect the tourism dataset without intentionally changing its original column names or stored values.

---

## Dataset

The checked-in tourism CSV contains **1,000 source records** across **8 distinct destination names**. Repeated names describe different records in the source; the recommender preserves the CSV and deduplicates by name for model fitting and recommendations.

### Dataset Features

- Destination Name
- State
- City
- Category
- Budget Category
- Budget Per Person (INR)
- Rating
- Best Season
- Suitable For
- Adventure Level
- Number of Reviews
- Food Cost Per Day (INR)
- Shopping Score
- Accessibility
- Ideal Duration
- Latitude
- Longitude
- Description

The dataset is cleaned, preprocessed, and explored through data analysis and feature engineering. Relevant numerical and categorical attributes are prepared for use by the recommendation models.

---

## Technologies Used

### Programming Language

- Python

### Libraries

- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit

### Machine Learning Techniques

- Content-Based Filtering
- CountVectorizer
- Cosine Similarity
- K-Nearest Neighbors (KNN)
- K-Means Clustering
- Hybrid Recommendation Scoring

### Development Tools

- Jupyter Notebook
- Visual Studio Code
- Git
- GitHub

### Mapping Integration

- Google Maps links for viewing destination locations

### Hybrid recommender dependencies

- Scikit-learn (`scikit-learn>=1.2`) for preprocessing, `NearestNeighbors`, `KMeans`, silhouette selection, `CountVectorizer`, and cosine similarity.

---

## Project Workflow

```text
Dataset Collection
        |
        v
Data Cleaning and Preprocessing
        |
        v
Exploratory Data Analysis (EDA)
        |
        v
Feature Engineering
        |
        v
Content Feature Extraction and Numerical Feature Preparation
        |
        v
<<<<<<< HEAD
Hybrid Content, KNN, and K-Means Recommendation System
        |
        v
Preference Filtering and Calibrated Hybrid Ranking
=======
Content-Based Similarity, KNN and K-Means Processing
        |
        v
User Preference Selection
        |
        v
Preference-Based Destination Matching
        |
        v
Hybrid Recommendation Scoring and Ranking
>>>>>>> bdebc2162c130eee4d5bd3b6fbe23af249a0fa6f
        |
        v
Google Maps Location Links
        |
        v
Streamlit Web Application
        |
        v
Personalized Tourist Destination Discovery
```

---

## Recommendation System

<<<<<<< HEAD
The project implements a preference-filtered hybrid recommendation system. A user can optionally select a seed destination on the Recommender page to retrieve similar destinations; the seed itself is excluded.
=======
The project implements a hybrid recommendation system that suggests and ranks destinations according to user selections and destination characteristics.
>>>>>>> bdebc2162c130eee4d5bd3b6fbe23af249a0fa6f

### Recommendation Process

1. Dataset Collection
2. Data Cleaning and Preprocessing
3. Feature Engineering
4. Exploratory Data Analysis
<<<<<<< HEAD
5. User Preference Selection
6. Filtering destinations by selected preferences
7. Retrieve content similarities, KNN neighbours, and K-Means groups
8. Normalize available signals and rank unique matching destinations
9. Display destination details and Google Maps links
=======
5. Content Feature Extraction using CountVectorizer
6. Content Similarity Calculation using Cosine Similarity
7. Numerical Feature Preparation for KNN
8. Destination Grouping using K-Means Clustering
9. User Preference Selection
10. Matching Destinations with Selected Preferences
11. Hybrid Recommendation Scoring using Content Similarity, KNN Proximity, Cluster Affinity (when a seed destination is selected), and Normalized Rating
12. Ranking and Displaying Recommended Destinations
13. Providing Google Maps Links for Destination Locations
>>>>>>> bdebc2162c130eee4d5bd3b6fbe23af249a0fa6f

### Recommendation Parameters

The recommendation process considers:

- Budget Category
- Destination Category
- Best Travel Season
- Traveller Type
- Destination Content and Features
- Destination Rating
- Similarity and Cluster Information

<<<<<<< HEAD
The recommender returns no more unique destinations than are present in the filtered dataset. Missing features are imputed during model preparation, and model errors are shown in the app rather than hidden.

### Tests

Run the focused recommender and preprocessing tests from the project root:

```bash
python -m unittest discover -s tests -v
```

The tests cover fitted KNN/K-Means/content models, seed exclusion, duplicate removal, hybrid score bounds and ordering, budget/season/traveller filters, empty results, destination lookup, missing values, and invalid datasets.
=======
The hybrid recommendation system combines the available recommendation signals to rank destinations relevant to the selected preferences. KNN helps identify nearby destinations in feature space, while K-Means provides cluster information that can contribute to recommendation ranking when a seed destination is selected.
>>>>>>> bdebc2162c130eee4d5bd3b6fbe23af249a0fa6f

---

## Screenshots

### Home Page

![Home Page](images/home.jpeg)

### Recommendation page
![Recommendation Page](images/recommendation.jpeg)

### Model page
![Model Page](images/model.jpeg)

### Favourite page
![Favourite Page](images/favourite.jpeg)

### Dataset page
![Dataset Page](images/dataset.jpeg)

### Analytics page
![Analytics page](images/analytics.jpg)

### Destination Search

![Destination Search](images/search.jpeg)

### About page
![About Page](images/about.jpeg)

---

## Installation

Clone the repository:

```bash
git clone https://github.com/rajpreetsinghsekhon/Tourist-Destination-Recommendation-System.git
```

Move to the project directory:

```bash
cd Tourist-Destination-Recommendation-System
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## How to Run

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

The application will display a local URL in the terminal, usually:

```text
http://localhost:8501
```

Open this URL in your web browser to use the application locally.

---

## Project Structure

```text
Tourist-Destination-Recommendation-System/
|
├── app.py
├── preprocessing.py
├── recommender.py
├── README.md
├── requirements.txt
├── .gitignore
├── Indian_Tourism_Dataset_1000.csv
├── tests/
|   └── test_recommender.py
|
├── data/
|   └── Indian_Tourism_Dataset_1000.csv
|
├── notebooks/
|   └── Tourist_Recommendation_Destination_System.ipynb
|
└── images/
    ├── home.jpeg
    ├── search.jpeg
    ├── recommendation.jpeg
    └── analytics.jpg
```

`app.py` loads the root CSV; the copy in `data/` is retained. The notebooks and existing image assets are retained as well.

## Files changed for the hybrid recommender

- `app.py` — cached model access and existing Recommender/Models page integration; existing navigation, filters, search, favourites, and analytics remain available.
- `preprocessing.py` — dataset cleaning, dynamic feature selection, imputation, scaling, and categorical encoding.
- `recommender.py` — fitted content similarity, nearest-neighbour retrieval, silhouette-selected K-Means, filters, and calibrated hybrid ranking.
- `tests/test_recommender.py` — focused model, filtering, preprocessing, and edge-case tests.
- `requirements.txt` — adds the Scikit-learn dependency.
- `README.md` — documents algorithms, known dataset limitations, test results, and run commands.

## Validation

Focused tests were run with `python -m unittest discover -s tests -v` (**11 tests passed**). The suite covers actual dataset model fitting, KNN/cluster/content outputs, duplicate and seed exclusion, filters, missing values, invalid inputs, insufficient matches, all existing app pages, search, and saving/viewing a favorite.

---

## Future Scope

Future enhancements for this project include:

- Integration with live tourism APIs.
- Hotel recommendation system.
- Flight booking integration.
- Weather forecasting.
- Nearby attractions recommendation.
- Restaurant recommendation.
- Interactive destination maps.
- Destination image gallery.
- User authentication and user profiles.
- AI-powered travel chatbot.
- Trip itinerary generation.
- Mobile application deployment.

---

## Live Demo

Explore the deployed application:

https://tourist-destination-recommendation-system.streamlit.app/

## GitHub Repository

View the project source code:

https://github.com/rajpreetsinghsekhon/Tourist-Destination-Recommendation-System

## Author

**Rajpreet Singh Sekhon**

B.Tech Computer Science and Engineering

Guru Nanak Dev Engineering College, Ludhiana

GitHub: [rajpreetsinghsekhon](https://github.com/rajpreetsinghsekhon)

LinkedIn: [Rajpreet Singh](https://www.linkedin.com/in/rajpreet-singh-37b216301/)

---

## License

This project is developed for educational and learning purposes.
"""
