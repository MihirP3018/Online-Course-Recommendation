
# 🎓 CourseFinder AI - Online Course Recommendation System

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)

## 📌 Project Overview

CourseFinder AI is a Machine Learning-based Online Course
Recommendation System designed to help learners discover
suitable courses based on historical user interactions,
course ratings, and course characteristics.

The project implements and evaluates five recommendation
approaches, including traditional recommendation techniques
and Machine Learning algorithms.

The best-performing model is selected based on recommendation
ranking metrics and integrated into an interactive Streamlit
web application.

The application supports both existing users and new users,
providing personalized or popularity-based recommendations
depending on the availability of historical user information.

---

## 🎯 Project Objectives

- Analyze historical user-course interactions.
- Perform Exploratory Data Analysis (EDA).
- Clean and preprocess the dataset.
- Create meaningful features for recommendation models.
- Implement multiple recommendation algorithms.
- Perform hyperparameter tuning and model evaluation.
- Compare models using recommendation ranking metrics.
- Select and serialize the best-performing model.
- Develop an interactive and responsive web application.
- Provide recommendations for existing and new users.

---

## 📊 Dataset Information

| Description | Value |
|-------------|-------|
| Total Records | 100,000 |
| Original Features | 14 |
| Unique Users | 43,242 |
| Unique Course Titles | 20 |
| Engineered Dataset Features | 31 |
| Recommendation Models | 5 |
| Selected Model | Artificial Neural Network (ANN) |

### Dataset Features

| Feature | Description |
|---------|-------------|
| user_id | Unique user identifier |
| course_id | Course identifier |
| course_name | Name of the course |
| instructor | Course instructor |
| difficulty_level | Course difficulty level |
| certification_offered | Certification availability |
| study_material_available | Study material availability |
| rating | User rating |
| feedback_score | User feedback score |
| course_duration_hours | Course duration in hours |
| course_price | Course price |
| enrollment_numbers | Course enrollment count |
| time_spent_hours | Time spent by the user |
| previous_courses_taken | Number of previous courses |

Course titles are used as recommendation items because
the original course identifiers are not consistently
associated with unique course names.

---

## 🔍 Exploratory Data Analysis

The following analyses were performed to understand
the dataset and identify meaningful patterns:

- Dataset shape and structure
- Missing value analysis
- Duplicate record analysis
- Statistical summary
- Numerical feature distributions
- Categorical feature distributions
- Course rating analysis
- Course popularity analysis
- Course price and duration analysis
- User engagement analysis
- Difficulty level analysis
- Certification availability analysis
- Study material availability analysis
- Correlation analysis
- User-course interaction analysis

---

## 🧹 Data Preprocessing

The preprocessing stage prepares the dataset for
recommendation model development.

### Preprocessing Steps

- Handling missing values
- Removing duplicate records
- Standardizing categorical values
- Validating numerical feature ranges
- Encoding categorical features
- Validating user ratings
- Aggregating repeated user-course interactions
- Filtering eligible users and courses
- Splitting training and testing data
- Feature scaling using StandardScaler
- Feature normalization using MinMaxScaler

Training-derived statistics and transformations are used
during model development to reduce data leakage.

---

## ⚙️ Feature Engineering

Additional features were created to improve the
representation of user behavior and course characteristics.

### Course-Level Features

- Price Per Hour
- Study Ratio
- Resource Score
- Average Course Rating
- Average Feedback Score
- Average Course Price
- Average Course Duration
- Average Price Per Hour
- Certification Rate
- Study Material Rate
- Unique User Count
- Beginner Course Share
- Intermediate Course Share
- Advanced Course Share

### Model-Specific Features

- User Average Rating
- User Rating Count
- User Rating Standard Deviation
- Course Average Rating
- Course Rating Count
- Course Rating Standard Deviation
- Rating Difference
- Rating Interaction
- Experience Score
- Popularity Score
- Rating Consistency

The supervised recommendation models use 17 input features
for rating prediction.

---

## 🤖 Recommendation Models

### 1. Popularity-Based Recommendation

Recommends courses based on historical course ratings
and rating counts.

A weighted rating formula is used to balance course
quality and popularity.

**Key techniques:**

- Weighted Average Rating
- Course Popularity Ranking
- Cold-Start Recommendation

### 2. Content-Based Filtering

Recommends courses based on similarities between
course characteristics and previously rated courses.

**Key techniques:**

- TF-IDF Vectorization
- Cosine Similarity
- Numerical Feature Normalization
- Weighted Similarity Scores

### 3. User-Based Collaborative Filtering

Identifies users with similar historical rating patterns
and recommends courses based on their preferences.

**Key techniques:**

- User-Course Interaction Matrix
- K-Nearest Neighbors (KNN)
- Cosine Similarity
- Sparse Matrix Representation

### 4. Support Vector Machine (SVM)

Uses Support Vector Regression to predict potential
user ratings for unseen courses.

**Key techniques:**

- LinearSVR
- StandardScaler
- GridSearchCV
- GroupKFold Cross-Validation
- Hyperparameter Tuning

### 5. Artificial Neural Network (ANN)

Uses a Multi-Layer Perceptron Regressor to learn
nonlinear relationships between user behavior
and course characteristics.

**Key techniques:**

- MLPRegressor
- ReLU Activation Function
- Adam Optimizer
- Early Stopping
- StandardScaler
- GridSearchCV
- Hyperparameter Tuning

---

## 📈 Model Evaluation

The recommendation models were evaluated using
Top-K recommendation ranking metrics.

### Evaluation Metrics

- **Precision@5:** Proportion of recommended courses
  that are relevant to the user.
- **Recall@5:** Proportion of relevant courses
  successfully recommended.
- **F1@5:** Harmonic mean of Precision@5 and Recall@5.
- **Hit Rate@5:** Proportion of users receiving at least
  one relevant recommendation.
- **NDCG@5:** Measures recommendation ranking quality,
  giving higher importance to relevant items near the top.

### Recommendation Model Performance

| Model | Precision@5 | Recall@5 | F1@5 | Hit Rate@5 | NDCG@5 |
|-------|------------:|---------:|-----:|-----------:|-------:|
| **ANN** | **0.0579** | **0.2894** | **0.0965** | **0.2895** | **0.1713** |
| Popularity-Based | 0.0567 | 0.2836 | 0.0945 | 0.2837 | 0.1674 |
| Collaborative Filtering | 0.0540 | 0.2701 | 0.0901 | 0.2702 | 0.1559 |
| Content-Based Filtering | 0.0535 | 0.2673 | 0.0891 | 0.2673 | 0.1552 |
| SVM | 0.0535 | 0.2677 | 0.0892 | 0.2677 | 0.1536 |
| Random Baseline | 0.0552 | 0.2760 | 0.0920 | 0.2760 | 0.1635 |

### Rating Prediction Performance

| Model | MAE | RMSE | R² Score |
|-------|----:|-----:|---------:|
| Mean Rating Baseline | 0.5906 | 0.7218 | -0.0002 |
| SVM | 0.5902 | 0.7224 | -0.0019 |
| ANN | 0.6112 | 0.7482 | -0.0745 |

---

## 🏆 Best Model Selection

The Artificial Neural Network (ANN) was selected
as the final recommendation model because it achieved
the highest NDCG@5 among the evaluated approaches.

| Metric | ANN Performance |
|--------|-----------------|
| Precision@5 | 5.79% |
| Recall@5 | 28.94% |
| F1@5 | 9.65% |
| Hit Rate@5 | 28.95% |
| NDCG@5 | 0.1713 |

The model achieved approximately 4.8% relative improvement
in NDCG@5 compared with the random recommendation baseline.

Although ANN achieved the best recommendation ranking
performance, its rating prediction performance was weaker
than the mean rating baseline.

The final model was therefore selected based on ranking
quality rather than rating prediction accuracy.

These results represent offline development evaluation
and have not been independently validated in production.

The selected model and its supporting components are
serialized using Joblib and stored in `final_model.pkl`.

---

## 🔄 Project Workflow

```mermaid
flowchart TD
    A[Raw Dataset] --> B[Exploratory Data Analysis]
    B --> C[Data Preprocessing]
    C --> D[Feature Engineering]
    D --> E[Final Processed Dataset]
    E --> F[Train-Test Split]

    F --> G[Popularity-Based]
    F --> H[Content-Based Filtering]
    F --> I[Collaborative Filtering]
    F --> J[Support Vector Regression]
    F --> K[Artificial Neural Network]

    G --> L[Model Evaluation]
    H --> L
    I --> L
    J --> L
    K --> L

    L --> M[Best Model Selection]
    M --> N[Model Serialization]
    N --> O[Streamlit Application]
    O --> P[Course Recommendations]
```

---

## 💻 Web Application

The CourseFinder AI application is developed using
Streamlit with separate HTML and CSS files for a
clean and modular application structure.

### 🏠 Home Page

- Project introduction
- Interactive application dashboard
- Total learner count
- Available course count
- Best-performing model information
- Searchable course catalog
- Course price and duration information

### 🎯 Recommendations Page

- Existing User and New User selection
- User ID input
- Adjustable number of recommendations
- Personalized ANN recommendations
- Popularity-based recommendations for new users
- Automatic fallback for unknown users
- Exclusion of previously rated courses
- Ranked recommendation cards
- Average course price
- Average course duration
- Certification rate progress bars
- Study material rate progress bars
- Automatic scrolling to recommendation results
- CSV download functionality
- Clear recommendation results

### 📊 Model Performance Page

- Best-performing model metrics
- Interactive model comparison charts
- Precision, Recall, F1, Hit Rate and NDCG comparison
- MAE and RMSE comparison
- R² Score comparison
- Model evaluation tables

### ℹ️ About Project Page

- Project overview
- Dataset information
- Recommendation models
- Project workflow
- Technologies used
- Project limitations
- Future improvements
- Developer information

### 🎨 User Interface Features

- Responsive application layout
- Custom HTML templates
- External CSS stylesheet
- Purple gradient theme
- Compact sidebar navigation
- Interactive Plotly visualizations
- Dynamic recommendation cards
- GitHub and LinkedIn profile links

---

## 🛠️ Technologies Used

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Recommendation Techniques | Content-Based, Collaborative, Popularity-Based |
| Neural Network | MLPRegressor |
| Text Processing | TF-IDF |
| Similarity Measurement | Cosine Similarity |
| Hyperparameter Tuning | GridSearchCV |
| Cross-Validation | GroupKFold |
| Scientific Computing | SciPy |
| Model Serialization | Joblib |
| Web Framework | Streamlit |
| Interactive Visualization | Plotly |
| Frontend | HTML5, CSS3, JavaScript |
| Navigation | Streamlit Option Menu |
| Development Tools | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |

---

## 📂 Project Structure

```text
Online-Course-Recommendation-System/
│
├── online_course_recommendation.ipynb
├── Online_Course_Model_Building.ipynb
├── final_course_dataset.csv
│
├── final_model.pkl
├── predictor.py
│
├── app.py
├── index.html
├── style.css
│
├── requirements.txt
├── README.md
└── .gitignore
```

### File Description

| File | Description |
|------|-------------|
| online_course_recommendation.ipynb | EDA, preprocessing and feature engineering |
| Online_Course_Model_Building.ipynb | Model training, tuning, evaluation and selection |
| final_course_dataset.csv | Final processed dataset |
| final_model.pkl | Serialized recommendation model and supporting components |
| predictor.py | Model loading, feature preparation and recommendation logic |
| app.py | Main Streamlit application |
| index.html | Reusable HTML templates, SVG icons and JavaScript |
| style.css | Application styling and responsive design |
| requirements.txt | Required Python libraries |
| README.md | Project documentation |
| .gitignore | Files excluded from version control |

---

## 🏗️ Application Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Application - app.py]

    C[HTML Templates - index.html] --> B
    D[CSS Styling - style.css] --> B

    B --> E[Recommendation Engine - predictor.py]
    E --> F[Saved Model - final_model.pkl]

    F --> G{User History Available?}

    G -->|Personalization Available| H[ANN Recommendation]
    G -->|Personalization Unavailable| I[Popularity-Based Recommendation]

    H --> J[Ranked Course Results]
    I --> J

    J --> K[Recommendation Cards]
    J --> L[CSV Download]
```

---

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/MihirP3018/Online-Course-Recommendation-System.git
```

### 2. Navigate to the Project Directory

```bash
cd Online-Course-Recommendation-System
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

### 5. Install Required Libraries

```bash
python -m pip install -r requirements.txt
```

Use a Python version compatible with the saved model
and the dependency versions in `requirements.txt`.

### 6. Run the Application

```bash
python -m streamlit run app.py
```

### 7. Open the Application

Open the following URL in your browser:

```text
http://localhost:8501
```

Make sure `final_model.pkl`, `predictor.py`,
`index.html`, and `style.css` are available
in the same directory as `app.py`.

Only load model files from trusted sources.

---

## 📖 How to Use

### Existing User

1. Open the Recommendations page.
2. Select Existing User.
3. Enter a valid User ID, such as 2.
4. Select the number of recommendations.
5. Click Get Recommendations.
6. View the recommended courses.
7. Download the results as a CSV file if required.

### New User

1. Open the Recommendations page.
2. Select New User.
3. Select the number of recommendations.
4. Click Get Recommendations.
5. Explore popularity-based course recommendations.

### Model Performance

1. Open the Model Performance page.
2. Select an evaluation metric.
3. Compare the performance of recommendation models.
4. Explore rating prediction metrics and evaluation tables.

---

## ☁️ Deployment

The application is designed for deployment on
Streamlit Community Cloud.

Deployment platform:

[Streamlit Community Cloud](https://share.streamlit.io/)

### Deployment Requirements

- GitHub repository
- app.py
- predictor.py
- index.html
- style.css
- final_model.pkl
- requirements.txt
- Compatible Python version

The original dataset and training notebooks are not
required to run the deployed application.

Ensure that the saved model and any published datasets
contain only synthetic, anonymized, or authorized
user information.

---

## ⚠️ Project Limitations

- The dataset contains only 20 unique course titles.
- Historical interactions per user are limited.
- Original course identifiers are inconsistent.
- New users receive popularity-based recommendations
  rather than fully personalized recommendations.
- Recommendation performance shows modest improvement
  over baseline approaches.
- Rating prediction models have negative R² scores.
- Course prices and durations represent historical averages.
- Certification and study material rates do not guarantee
  current availability.
- The application is a portfolio prototype and is not
  intended as a production recommendation platform.

---

## 🔮 Future Improvements

- Integrate detailed course descriptions.
- Add course categories and topic information.
- Include user interests and learning objectives.
- Develop a hybrid recommendation system.
- Implement advanced recommendation ranking techniques.
- Explore deep learning-based recommendation approaches.
- Improve cold-start recommendations.
- Add user authentication and profile management.
- Integrate a real-time course catalog.
- Evaluate models using an independent test dataset.
- Implement real-time user feedback.
- Develop a REST API using FastAPI.
- Add Docker-based deployment.

---

## 📚 Key Learnings

Through this project, I gained practical experience in:

- End-to-end Data Science project development
- Exploratory Data Analysis
- Data Cleaning and Preprocessing
- Feature Engineering
- Recommendation System Development
- Supervised Machine Learning
- Neural Network Implementation
- Hyperparameter Tuning
- Recommendation Ranking Metrics
- Model Evaluation and Selection
- Model Serialization
- Streamlit Application Development
- HTML and CSS Integration
- Modular Application Architecture
- Machine Learning Model Deployment

---

## 👨‍💻 Developer

### Mihir Prajapati

**Data Science | Machine Learning | Artificial Intelligence**

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/MihirP3018)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/mihir-3018-prajapati/)

---

## ⭐ Support

If you find this project useful, consider giving
the repository a star on GitHub.

Suggestions, feedback, and contributions are welcome.

---

<p align="center">
    Developed by <b>Mihir Prajapati</b>
</p>

<p align="center">
    🎓 CourseFinder AI | Discover Your Next Learning Opportunity
</p>
