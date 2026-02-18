 Restaurant Recommendation System
 Project Overview

This project implements an Advanced Content-Based Restaurant Recommendation System that suggests restaurants based on user preferences such as:

Cuisine preference

City

Price range

Online delivery option

The system uses Natural Language Processing (TF-IDF), Feature Engineering, and Cosine Similarity to compute personalized restaurant recommendations.

This project satisfies all the requirements of a complete recommendation system including preprocessing, modeling, testing, and evaluation.

  Objective

To create a restaurant recommendation system that:

Preprocesses restaurant data

Encodes categorical variables

Uses content-based filtering

Recommends restaurants based on similarity

Evaluates recommendation quality using Precision@K

 Approach Used

This system uses a Content-Based Filtering Approach, which means:

Recommendations are based on restaurant features.

It does NOT depend on other users' behavior.

It calculates similarity between user preferences and restaurant features.

 System Architecture
1️ Data Preprocessing

Removed irrelevant columns

Handled missing values

Filtered unrated restaurants

Normalized numerical features

One-hot encoded categorical features

2️ Feature Engineering

The system uses three types of features:

Feature Type	Method Used
Text (Cuisine)	TF-IDF Vectorization
Numerical (Votes, Cost, Price)	MinMax Scaling
Categorical (City, Delivery)	OneHot Encoding

All features are combined into a single feature matrix.

3️ Similarity Calculation

Cosine Similarity is used to compute similarity between:

User preference vector

Restaurant feature vectors

4️ Ranking Strategy

Final recommendation score:

Final Score =
0.7 × Similarity Score
+ 0.3 × Quality Score


Where:

Quality Score =

0.6 × Normalized Rating
+ 0.4 × Normalized Votes

 Evaluation Method

The system evaluates recommendation quality using:

 Precision@K

Precision@K measures how many of the top recommended restaurants are relevant.

Formula:

Precision@K = Relevant Recommendations / K


This ensures the system is not just generating results, but generating relevant results.

 Project Structure
Restaurant-Recommendation-System/
│
├── zomato.csv
├── main.py
├── README.md

 Installation & Setup
1️ Install Required Libraries
pip install pandas numpy scikit-learn

2️ Run the Script
python recommendation_system.py

 Sample Test Case

Example user input:

recommend_restaurants(
    preferred_cuisine="North Indian",
    preferred_city="New Delhi",
    preferred_price_range=3,
    online_delivery="Yes",
    top_n=5
)


Output:

Top 5 recommended restaurants

Sorted by Final Recommendation Score

 Why This System Is Advanced

✔ Uses NLP (TF-IDF)
✔ Uses structured preprocessing pipeline
✔ Combines text + categorical + numerical features
✔ Uses cosine similarity
✔ Implements ranking strategy
✔ Includes evaluation metric
✔ Fully content-based (no external API required)

