🛒 ShopSmart – E-Commerce Purchase Prediction

A machine learning project that predicts whether an online store visitor will complete a purchase, based on their session behaviour. Built with a pruned Decision Tree classifier and deployed as a Streamlit web app.

📌 Problem Statement

ShopSmart, an e-commerce company, wants to better understand the behaviour of visitors browsing its online store. Every day, thousands of users navigate through product pages, spend varying amounts of time on the website, and interact differently with content. The company is currently unable to accurately predict which visitors are likely to complete a purchase, resulting in inefficient marketing strategies and lost revenue opportunities.

The company collected data from 12,330 individual user sessions over a period of one year. Each session represents a unique visitor, avoiding bias from specific users, promotional campaigns, seasonal trends, or special events. The dataset has a mix of numerical and categorical features describing browsing behaviour.

Task: As a Machine Learning Engineer, build a predictive model that determines whether a visitor is likely to make a purchase by:

Performing exploratory data analysis (EDA)
Applying feature preprocessing and transformations
Developing a Decision Tree based classification model, using pruning to improve performance

Since the dataset is imbalanced, performance is evaluated using the F1 score, with a benchmark of 0.55.

📊 Dataset Description
Feature Name	Description
Administrative	Number of pages visited related to account management (login, profile, etc.)
Administrative_Duration	Total time (in seconds) spent on administrative pages
Informational	Number of informational pages visited (FAQ, policies, etc.)
Informational_Duration	Total time (in seconds) spent on informational pages
ProductRelated	Number of product-related pages visited
ProductRelated_Duration	Total time (in seconds) spent on product-related pages
BounceRates	Percentage of visitors who leave the site after viewing one page
ExitRates	Percentage of exits from a page
PageValues	Average value of pages visited before completing a transaction
SpecialDay	Closeness of the visit date to a special day (e.g., Valentine's Day, Mother's Day)
Month	Month of the visit (Feb, Mar, May, etc.)
OperatingSystems	Operating system used by the visitor (encoded)
Browser	Browser used by the visitor (encoded)
Region	Geographic region of the visitor (encoded)
TrafficType	Source of traffic (e.g., direct, referral, ads)
VisitorType	Type of visitor (Returning_Visitor, New_Visitor, Other)
Weekend	Whether the visit occurred on a weekend
Revenue	Target variable – whether the visitor made a purchase
⚙️ Approach
Data cleaning – removed duplicate rows
Encoding – One-Hot Encoding for Month and VisitorType; binary mapping for Weekend and Revenue
Train/test split – 80/20, random_state=42
Baseline – unpruned Decision Tree (overfits the training data)
Pruning – tuned max_depth, min_samples_split, and cost-complexity pruning (ccp_alpha, selected with 5-fold GridSearchCV on F1)
Final model – DecisionTreeClassifier(max_depth=6, min_samples_split=12, ccp_alpha≈0.00158)
📈 Results (test set)
Metric	Score
Accuracy	0.900
Precision	0.677
Recall	0.624
F1 Score	0.649 (benchmark: 0.55 ✅)
🗂️ Project Structure
DT_project/
├── app.py                          # Streamlit web app
├── DT_Shop_Smart_E-Commerce.ipynb  # EDA, preprocessing, training
├── shopsmart_model.pkl             # Trained Decision Tree
├── shopsmart_encoder.pkl           # Fitted OneHotEncoder
├── feature_columns.pkl             # Training feature order
├── requirements.txt
└── README.md
🚀 Run Locally
bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
streamlit run app.py
🛠️ Tech Stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Streamlit · joblib

👤 Author

Tanshu Tete – B.Tech Electronics Engineering, G.H. Raisoni College of Engineering