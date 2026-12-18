import streamlit as st
import pandas as pd
import plotly.express as px
import streamlit.components.v1 as components
import re

from pathlib import Path
from html import escape
from string import Template
from streamlit_option_menu import option_menu
from predictor import load_model, recommend_courses

# PAGE CONFIGURATION
st.set_page_config(
    page_title = 'CourseFinder AI',
    page_icon = '🎓',
    layout = 'wide',
    initial_sidebar_state = 'expanded'
)

# FILE PATHS
BASE_DIR = Path(__file__).resolve().parent
CSS_PATH = BASE_DIR / 'style.css'
HTML_PATH = BASE_DIR / 'index.html'

# LOAD EXTERNAL CSS
st.html(CSS_PATH)

# LOAD HTML TEMPLATES
def load_html_templates():
    html_content = HTML_PATH.read_text(encoding = 'utf-8')
    pattern = (
        r'<!-- START: (\w+) -->'
        r'(.*?)'
        r'<!-- END: \1 -->'
    )

    templates = re.findall(
        pattern,
        html_content,
        flags = re.DOTALL
    )

    return {
        name: content.strip()
        for name, content in templates
    }

html_templates = load_html_templates()

# RENDER HTML TEMPLATE
def render_html(template_name, **kwargs):
    template = Template(html_templates[template_name])

    return template.substitute(**kwargs)

# LOAD SAVED MODEL
@st.cache_resource
def get_model():
    return load_model()

try:
    loaded_model = get_model()

except FileNotFoundError:
    st.error('final_model.pkl file not found.')
    st.info(
        'Place final_model.pkl in the same folder '
        'as app.py and predictor.py.'
    )

    st.stop()

except Exception as e:
    st.error(f'Unable to load model: {e}')
    st.info(
        'Check your installed library versions '
        'and saved model file.'
    )

    st.stop()

# MODEL INFORMATION
model_name = loaded_model['model_name']
model_courses = loaded_model['model_courses']
user_history = loaded_model['user_history']
evaluation_results = loaded_model['evaluation_results']
rating_results = loaded_model['rating_results']
total_users = len(user_history)
total_courses = model_courses['course_name'].nunique()
total_models = len(evaluation_results)

# AUTO SCROLL FUNCTION
def scroll_to_results():
    components.html(
        render_html('auto_scroll'),
        height = 0,
        width = 0
    )

# COURSE CARD FUNCTION
def display_course_card(course):
    rank = int(course['Rank'])
    name = escape(str(course['course_name']))
    price = float(course['average_price'])
    duration = float(course['average_duration'])
    certification = float(course['certification_rate']) * 100
    study_material = float(course['study_material_rate']) * 100
    certification = max(0, min(100, certification))
    study_material = max(0, min(100, study_material))
    card_html = render_html(
        'course_card',
        rank = rank,
        name = name,
        price = f'{price:.2f}',
        duration = f'{duration:.2f}',
        certification = f'{certification:.1f}',
        study_material = f'{study_material:.1f}'
    )

    st.html(card_html)

# SIDEBAR NAVIGATION
with st.sidebar:

    # Application Header
    st.html(render_html('sidebar_brand'))

    # Navigation Menu
    selected_page = option_menu(
        menu_title = None,
        options = [
            'Home', 'Recommendations',
            'Model Performance', 'About Project'
        ],

        icons = [
            'house-door', 'bullseye',
            'bar-chart-line', 'info-circle'
        ],

        default_index = 0,
        orientation = 'vertical',
        key = 'main_navigation',
        styles = {
            'container': {
                'padding': '0px',
                'margin': '0px',
                'background-color': 'transparent',
                'border': 'none',
                'max-width': '100%'
            },

            'icon': {'font-size': '15px'},

            'nav-link': {
                'font-size': '14px',
                'text-align': 'left',
                'margin': '2px 0px',
                'padding': '7px 10px',
                'line-height': '1.4',
                'border-radius': '8px',
                'font-weight': '500',
                '--hover-color': 'rgba(99, 102, 241, 0.12)'
            },

            'nav-link-selected': {
                'background-color': '#4f46e5',
                'color': '#ffffff',
                'font-weight': '600',
                'border-radius': '8px'
            }
        }
    )

    # Page Mapping
    page_mapping = {
        'Home': '🏠 Home',
        'Recommendations': '🎯 Recommendations',
        'Model Performance': '📊 Model Performance',
        'About Project': 'ℹ️ About Project'
    }

    page = page_mapping[selected_page]

    # Developer Profile Section
    st.html(render_html('sidebar_developer'))

# HOME PAGE
if page == '🏠 Home':
    st.html(render_html('home_hero'))

    col1, col2, col3, col4 = st.columns(4)

    col1.metric('Total Learners', f'{total_users:,}')
    col2.metric('Course Titles', total_courses)
    col3.metric('Models Evaluated', total_models)
    col4.metric('Best Model', model_name)

    st.divider()

    st.subheader('How It Works')

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('### 👤 User Profile')
        st.write(
            'Enter your existing User ID or '
            'continue as a new learner.'
        )

    with col2:
        st.markdown('### 🧠 AI Recommendation')
        st.write(
            'The trained model analyzes historical '
            'user ratings and course characteristics.'
        )

    with col3:
        st.markdown('### 🎯 Discover Courses')
        st.write(
            'Receive ranked course recommendations '
            'while excluding previously rated courses.'
        )

    st.divider()

    st.subheader('Available Courses')
    search_course = st.text_input(
        'Search Courses',
        placeholder = 'Enter a course name...'
    )

    available_courses = model_courses.copy()
    if search_course:
        available_courses = available_courses[
            available_courses['course_name'].str.contains(
                search_course,
                case = False,
                regex = False,
                na = False
            )
        ]

    if available_courses.empty:
        st.warning('No matching courses found.')

    else:
        st.dataframe(
            available_courses[
                ['course_name', 'average_price', 'average_duration']
            ].round(2),

            hide_index = True,
            use_container_width = True,
            column_config = {
                'course_name': 'Course Name',
                'average_price':
                    st.column_config.NumberColumn(
                        'Average Price',
                        format = '%.2f'
                    ),

                'average_duration':
                    st.column_config.NumberColumn(
                        'Duration (Hours)',
                        format = '%.2f'
                    )
            }
        )

    st.info(
        'Open the Recommendations page from '
        'the sidebar to discover your next course.'
    )

# RECOMMENDATION PAGE
elif page == '🎯 Recommendations':
    st.title('🎯 Course Recommendations')
    st.write(
        'Discover courses based on your learning '
        'history and available course information.'
    )

    st.divider()

    # User Type Selection
    user_type = st.segmented_control(
        'Select User Type',
        options = ['Existing User', 'New User'],
        default = 'Existing User',
        selection_mode = 'single',
        format_func = lambda option: (
            '👤 Existing User'
            if option == 'Existing User'
            else '👤 New User'
        ),

        key = 'user_type_selector'

    ) or 'Existing User'

    if user_type == 'Existing User':
        st.info(
            'Enter your User ID to receive '
            'recommendations based on historical data.'
        )

    else:
        st.info(
            'New users receive recommendations '
            'based on popular course ratings.'
        )

    # Recommendation Form
    with st.form('recommendation_form'):
        user_id_input = st.number_input(
            'Enter User ID',
            min_value = 1,
            value = 2,
            step = 1,
            disabled = (user_type == 'New User')
        )

        max_recommendations = min(10, total_courses)
        n = st.slider(
            'Number of Recommendations',
            min_value = 1,
            max_value = max_recommendations,
            value = min(5, max_recommendations)
        )

        submitted = st.form_submit_button(
            '✨ Get Recommendations',
            use_container_width = True
        )

    # Initialize Auto Scroll
    should_scroll = False

    # Generate Recommendations
    if submitted:
        user_id = (
            int(user_id_input)
            if user_type == 'Existing User'
            else -1
        )

        try:
            with st.spinner('Finding suitable courses for you...'):
                recommendations = recommend_courses(
                    loaded_model,
                    user_id,
                    n
                )

            st.session_state['recommendations'] = (recommendations)
            st.session_state['recommendation_user'] = (user_id)
            st.session_state['recommendation_user_type'] = (user_type)
            st.session_state['requested_count'] = n

            should_scroll = True

        except Exception as e:
            st.session_state.pop('recommendations', None)
            st.error(f'Recommendation failed: {e}')

    # Display Recommendations
    if 'recommendations' in st.session_state:
        recommendations = st.session_state['recommendations']
        user_id = st.session_state['recommendation_user']
        result_user_type = st.session_state['recommendation_user_type']
        requested_count = st.session_state['requested_count']

        # Auto Scroll Target
        st.html(render_html('scroll_target'))

        st.divider()

        if result_user_type == 'Existing User':
            st.caption(f'Recommendation results for User ID: {user_id}')

        else:
            st.caption('Recommendation results for a new user')

        if recommendations.empty:
            st.warning(
                'No new courses are available '
                'for this user.'
            )

        else:
            personalized = (
                model_name in ['ANN', 'SVM']
                and user_id in loaded_model[
                    'user_stats'
                ].index
            )

            if personalized:
                st.success(
                    f'{len(recommendations)} personalized '
                    f'courses found using {model_name}.'
                )

            else:

                if (
                    result_user_type == 'Existing User'
                    and user_id not in user_history
                ):

                    st.warning(
                        'User ID not found. '
                        'Showing popular courses instead.'
                    )

                elif result_user_type == 'Existing User':
                    st.info(
                        'Personalized model features are '
                        'unavailable for this user. '
                        'Showing popularity-based recommendations.'
                    )

                st.success(
                    f'{len(recommendations)} popular '
                    'courses found.'
                )

            if len(recommendations) < requested_count:
                st.info(
                    f'Only {len(recommendations)} new '
                    'courses are available for this user.'
                )

            # Recommendation Summary
            col1, col2, col3 = st.columns(3)
            col1.metric('Recommended Courses', len(recommendations))
            col2.metric('Average Price', f"{recommendations['average_price'].mean():.2f}")
            col3.metric(
                'Average Duration',
                f"{recommendations['average_duration'].mean():.1f} hrs"
            )

            st.divider()

            st.subheader('Recommended Courses')

            # Display Course Cards
            for _, course in recommendations.iterrows():
                display_course_card(course)

            st.caption(
                'Prices, durations, certification rates '
                'and study material rates represent '
                'historical course-title averages.'
            )

            # Download Recommendations
            csv = recommendations.to_csv(
                index = False
            ).encode('utf-8')

            st.download_button(
                label = '⬇️ Download Recommendations',
                data = csv,
                file_name = 'course_recommendations.csv',
                mime = 'text/csv',
                use_container_width = True
            )

            # Clear Recommendation Results
            if st.button('🔄 Clear Recommendations',use_container_width = True):
                for key in [
                    'recommendations', 'recommendation_user',
                    'recommendation_user_type', 'requested_count'
                ]:
                    st.session_state.pop(key, None)

                st.rerun()

        # Automatically Scroll to Results
        if should_scroll:
            scroll_to_results()

# MODEL PERFORMANCE PAGE
elif page == '📊 Model Performance':
    st.title('📊 Model Performance')
    st.write(
        'Compare the performance of the recommendation '
        'models evaluated during model building.'
    )

    selected_result = evaluation_results[
        evaluation_results['Model'] == model_name
    ].iloc[0]

    st.subheader(f'Best Performing Model: {model_name}')

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric('Precision@5', f"{selected_result['Precision@5']:.2%}")
    col2.metric('Recall@5', f"{selected_result['Recall@5']:.2%}")
    col3.metric('F1@5', f"{selected_result['F1@5']:.2%}")
    col4.metric('Hit Rate@5', f"{selected_result['Hit Rate@5']:.2%}")
    col5.metric('NDCG@5', f"{selected_result['NDCG@5']:.4f}")

    st.divider()

    # Recommendation Model Comparison
    st.subheader('Recommendation Model Comparison')
    metric = st.selectbox(
        'Select Evaluation Metric',
        [
            'NDCG@5', 'Precision@5',
            'Recall@5', 'F1@5',
            'Hit Rate@5'
        ]
    )

    chart_data = evaluation_results.sort_values(
        metric,
        ascending = False
    )

    fig = px.bar(
        chart_data,
        x = 'Model',
        y = metric,
        color = 'Model',
        text_auto = '.4f',
        title = f'Model Comparison - {metric}',
        color_discrete_sequence = px.colors.qualitative.Pastel
    )

    fig.update_layout(
        showlegend = False,
        xaxis_title = 'Recommendation Models',
        yaxis_title = metric,
        height = 450
    )

    fig.update_traces(textposition = 'outside')
    st.plotly_chart(fig, use_container_width = True)

    st.subheader('Evaluation Results')
    st.dataframe(
        evaluation_results.round(4),
        hide_index = True,
        use_container_width = True
    )

    st.divider()

    # Rating Prediction Performance
    st.subheader('Rating Prediction Performance')
    fig2 = px.bar(
        rating_results,
        x = 'Model',
        y = ['MAE', 'RMSE'],
        barmode = 'group',
        text_auto = '.4f',
        title = 'MAE and RMSE Comparison',
        color_discrete_sequence = [
            '#6366f1',
            '#14b8a6'
        ]
    )

    fig2.update_layout(
        height = 450,
        xaxis_title = 'Models',
        yaxis_title = 'Prediction Error',
        legend_title = 'Metrics'
    )

    st.plotly_chart(fig2, use_container_width = True)

    # R2 Score Comparison
    if 'R2 Score' in rating_results.columns:
        fig3 = px.bar(
            rating_results,
            x = 'Model',
            y = 'R2 Score',
            color = 'Model',
            text_auto = '.4f',
            title = 'R² Score Comparison'
        )

        fig3.update_layout(
            showlegend = False,
            height = 400,
            xaxis_title = 'Models',
            yaxis_title = 'R² Score'
        )

        st.plotly_chart(fig3, use_container_width = True)

    st.dataframe(
        rating_results.round(4),
        hide_index = True,
        use_container_width = True
    )

    st.info(
        f'{model_name} was selected based on '
        'recommendation ranking performance (NDCG@5).'
    )

    st.caption(
        'These are offline development evaluation results, '
        'not independently validated production metrics.'
    )

# ABOUT PROJECT PAGE
elif page == 'ℹ️ About Project':
    st.title('ℹ️ About Project')
    st.subheader('Project Overview')
    st.write("""
        The Online Course Recommendation System is a
        Machine Learning project designed to recommend
        courses based on historical user interactions,
        ratings and course characteristics.

        The system evaluates multiple recommendation
        approaches and selects the best-performing model
        using recommendation ranking metrics.
    """)

    st.divider()

    st.subheader('Dataset Information')
    col1, col2, col3 = st.columns(3)

    col1.metric('Historical Records', '100,000')
    col2.metric('Total Users', f'{total_users:,}')
    col3.metric('Course Titles', total_courses)

    st.divider()

    st.subheader('Recommendation Models')
    st.markdown("""
        - Popularity-Based Recommendation
        - Content-Based Filtering
        - User-Based Collaborative Filtering
        - Support Vector Machine (SVM)
        - Artificial Neural Network (ANN)
    """)

    st.divider()

    st.subheader('Project Workflow')
    st.markdown("""
        1. Exploratory Data Analysis
        2. Data Preprocessing
        3. Feature Engineering
        4. Model Building
        5. Hyperparameter Tuning
        6. Model Evaluation
        7. Best Model Selection
        8. Model Serialization
        9. Streamlit Deployment
    """)

    st.divider()

    st.subheader('Technologies Used')

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
            - Python
            - Pandas
            - NumPy
            - Scikit-learn
        """)

    with col2:
        st.markdown("""
            - SciPy
            - Joblib
            - Plotly
            - Streamlit
        """)

    st.divider()

    st.subheader('Project Limitations')
    st.write("""
        The dataset contains limited historical interactions
        per user and a small number of unique course titles.

        Recommendation performance is modest compared with
        random and popularity-based baselines.

        The selected model is intended for a portfolio
        prototype rather than a production recommendation
        platform.

        Course prices, durations and resource availability
        represent historical averages rather than verified
        current course offerings.
    """)

    st.divider()

    st.subheader('Future Improvements')
    st.markdown("""
        - Add detailed course descriptions and categories.
        - Include user interests and learning goals.
        - Improve personalized ranking performance.
        - Evaluate using an independent test dataset.
        - Integrate a real-time course catalog.
    """)

    st.divider()

    # Developer Information

    st.subheader('Developer')
    st.markdown('### Mihir Prajapati')
    st.write(
        'Data Science | Machine Learning | '
        'Artificial Intelligence'
    )

    st.caption(
        'Explore my projects and connect with me '
        'using the GitHub and LinkedIn links in the sidebar.'
    )

# FOOTER
st.divider()
st.html(render_html('footer'))