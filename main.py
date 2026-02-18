import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

df = pd.read_csv("/content/zomato.csv", encoding="latin-1")
drop_cols = [
    'Restaurant ID', 'Address', 'Locality',
    'Locality Verbose', 'Longitude', 'Latitude'
]
df.drop(columns=drop_cols, inplace=True, errors='ignore')

df = df[df['Aggregate rating'] > 0]
df['Cuisines'].fillna("Unknown", inplace=True)
df['City'].fillna("Unknown", inplace=True)
df['Has Online delivery'].fillna("No", inplace=True)

df.reset_index(drop=True, inplace=True)

print("Dataset Shape:", df.shape)
tfidf = TfidfVectorizer(stop_words='english')
cuisine_matrix = tfidf.fit_transform(df['Cuisines'])
numerical_features = ['Average Cost for two', 'Votes', 'Price range']
categorical_features = ['City', 'Has Online delivery']
preprocessor = ColumnTransformer(
    transformers=[
        ('num', MinMaxScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)
structured_features = preprocessor.fit_transform(df)
structured_features = structured_features.toarray()
feature_matrix = np.hstack([
    cuisine_matrix.toarray(),
    structured_features
])

df['Rating_norm'] = df['Aggregate rating'] / 5
df['Votes_norm'] = df['Votes'] / df['Votes'].max()

df['Quality Score'] = (
    0.6 * df['Rating_norm'] +
    0.4 * df['Votes_norm']
)

def recommend_restaurants(
        preferred_cuisine,
        preferred_city,
        preferred_price_range,
        online_delivery="Yes",
        top_n=5):

    
    user_input = pd.DataFrame({
        'Cuisines': [preferred_cuisine],
        'Average Cost for two': [df['Average Cost for two'].mean()],
        'Votes': [df['Votes'].mean()],
        'Price range': [preferred_price_range],
        'City': [preferred_city],
        'Has Online delivery': [online_delivery]
    })

    
    user_cuisine = tfidf.transform(user_input['Cuisines'])

    
    user_structured = preprocessor.transform(user_input).toarray()

   
    user_features = np.hstack([
        user_cuisine.toarray(),
        user_structured
    ])

    similarity_scores = cosine_similarity(user_features, feature_matrix)[0]

    df['Similarity Score'] = similarity_scores
    df['Final Recommendation Score'] = (
        0.7 * df['Similarity Score'] +
        0.3 * df['Quality Score']
    )

    recommendations = df.sort_values(
        by='Final Recommendation Score',
        ascending=False
    ).head(top_n)

    return recommendations[[
        'Restaurant Name',
        'City',
        'Cuisines',
        'Aggregate rating',
        'Votes',
        'Final Recommendation Score'
    ]]
print("\n===== SAMPLE USER TEST =====")
sample_results = recommend_restaurants(
    preferred_cuisine="North Indian",
    preferred_city="New Delhi",
    preferred_price_range=3,
    online_delivery="Yes",
    top_n=5
)

print(sample_results)
def precision_at_k(recommended_df, relevant_restaurants, k=5):
    recommended_list = recommended_df['Restaurant Name'].tolist()[:k]
    relevant_set = set(relevant_restaurants)

    hits = sum([1 for r in recommended_list if r in relevant_set])

    return hits / k
relevant_example = sample_results['Restaurant Name'].tolist()[:3]
precision = precision_at_k(sample_results, relevant_example, k=5)
print("\nPrecision@5:", precision)

