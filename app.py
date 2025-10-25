import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="Career Path Recommender",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .recommendation-card {
        background-color: #8A4622;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #1f77b4;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .match-score {
        font-size: 1.2rem;
        font-weight: bold;
        color: #1f77b4;
        background-color: #e3f2fd;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        display: inline-block;
    }
    .skill-tag {
        background-color: #1f77b4;
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 15px;
        margin: 0.2rem;
        display: inline-block;
        font-size: 0.8rem;
    }
    .section-header {
        color: #1f77b4;
        border-bottom: 2px solid #1f77b4;
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

def create_career_data():
    """Create complete career data - no external file needed"""
    career_data = {
        'Job Title': [
            'Data Scientist', 'Web Developer', 'Software Engineer', 
            'Data Analyst', 'Business Analyst', 'UX Designer',
            'Digital Marketing Manager', 'Financial Analyst',
            'DevOps Engineer', 'Cloud Architect'
        ],
        'Skills': [
            'Python SQL Statistics MachineLearning DeepLearning',
            'HTML CSS JavaScript React NodeJS',
            'Java Python C++ Algorithms DataStructures',
            'Python SQL Excel Statistics Visualization',
            'SQL Requirements Analysis Communication Presentation',
            'Figma UserResearch Design Prototyping Wireframing',
            'SEO SEM SocialMedia Analytics Marketing Strategy',
            'Excel Accounting FinancialModeling DataAnalysis',
            'Docker Kubernetes AWS Linux CI/CD',
            'AWS Azure Cloud Networking Security'
        ],
        'Interest_Domain': [
            'Technology', 'Technology', 'Technology', 'Technology',
            'Business', 'Creative', 'Business', 'Business',
            'Technology', 'Technology'
        ],
        'Work_Style': [
            'Analytical', 'Creative', 'Analytical', 'Analytical',
            'Analytical', 'Creative', 'Social', 'Analytical',
            'Technical', 'Technical'
        ],
        'Minimum_Education': [
            "Master's", "Bachelor's", "Bachelor's", "Bachelor's",
            "Bachelor's", "Bachelor's", "Bachelor's", "Bachelor's",
            "Bachelor's", "Bachelor's"
        ],
        'Salary_Range': [
            '$100,000-$150,000', '$60,000-$100,000', '$80,000-$130,000',
            '$50,000-$90,000', '$65,000-$110,000', '$60,000-$100,000',
            '$50,000-$90,000', '$60,000-$100,000', '$90,000-$140,000',
            '$100,000-$160,000'
        ],
        'Job_Outlook': [
            'Very High', 'High', 'Very High', 'High',
            'High', 'High', 'High', 'Medium',
            'Very High', 'Very High'
        ]
    }
    return pd.DataFrame(career_data)

@st.cache_data
def load_data():
    """Load career data - uses built-in data, no external file needed"""
    df = create_career_data()
    
    # Create a combined content field for analysis
    df['content'] = (
        df['Skills'] + " " + 
        df['Interest_Domain'] + " " + 
        df['Work_Style'] + " " + 
        df['Minimum_Education']
    )
    
    return df

def setup_recommendation_system(df):
    """Set up the TF-IDF vectorizer"""
    tfidf = TfidfVectorizer(stop_words='english', max_features=1000)
    tfidf.fit(df['content'])
    return tfidf

def get_recommendations(user_input, df, tfidf, top_n=5):
    """Get career recommendations based on user input"""
    try:
        # Transform user input and career data
        user_vector = tfidf.transform([user_input])
        career_vectors = tfidf.transform(df['content'])
        
        # Calculate similarity
        cosine_sim = cosine_similarity(user_vector, career_vectors)
        sim_scores = list(enumerate(cosine_sim[0]))
        
        # Sort by similarity score
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top N recommendations
        sim_scores = sim_scores[:top_n]
        
        recommendations = []
        for idx, score in sim_scores:
            if score > 0.1:  # Only include meaningful matches
                career = df.iloc[idx]
                recommendations.append({
                    'Job Title': career['Job Title'],
                    'Match Score': round(score * 100, 2),
                    'Skills': career['Skills'],
                    'Interest Domain': career['Interest_Domain'],
                    'Work Style': career['Work_Style'],
                    'Minimum Education': career['Minimum_Education'],
                    'Salary Range': career['Salary_Range'],
                    'Job Outlook': career['Job_Outlook']
                })
        
        return recommendations
    
    except Exception as e:
        st.error(f"Error in recommendation system: {str(e)}")
        return []

def analyze_skills_gap(user_skills, recommended_skills):
    """Analyze the gap between user skills and required skills"""
    user_skill_list = [skill.strip().lower() for skill in user_skills.split(',')]
    recommended_skill_list = [skill.strip().lower() for skill in recommended_skills.split()]
    
    missing_skills = [skill for skill in recommended_skill_list if skill not in user_skill_list]
    return missing_skills[:5]

def main():
    """Main application function"""
    
    # Header
    st.markdown('<h1 class="main-header">🚀 Career Path Recommender</h1>', unsafe_allow_html=True)
    st.markdown("### Discover your ideal career based on your skills and interests!")
    
    # Load data - uses built-in data, no CSV needed
    df = load_data()
    
    # Display available careers
    with st.expander("📊 View Available Careers in Database"):
        display_df = df[['Job Title', 'Interest_Domain', 'Work_Style']].copy()
        st.dataframe(display_df, use_container_width=True)
    
    # Setup recommendation system
    tfidf = setup_recommendation_system(df)
    
    # Sidebar for user input
    st.sidebar.header("🎯 Your Profile")
    
    with st.sidebar:
        st.subheader("Tell us about yourself")
        
        user_skills = st.text_area(
            "Your Skills (comma-separated):",
            placeholder="e.g., Python, SQL, Communication, Problem Solving",
            help="List your technical and soft skills separated by commas",
            value="Python, SQL, Analysis, Communication"
        )
        
        user_interests = st.selectbox(
            "Primary Interest Domain:",
            ["Technology", "Business", "Creative", "Analytical", "Social"]
        )
        
        work_style = st.selectbox(
            "Preferred Work Style:",
            ["Analytical", "Creative", "Social", "Leadership", "Technical"]
        )
        
        education = st.selectbox(
            "Your Education Level:",
            ["High School", "Associate's", "Bachelor's", "Master's", "PhD"]
        )
        
        experience = st.slider("Years of Experience:", 0, 20, 2)
        
        submitted = st.button("🔍 Find My Career Matches!", type="primary", use_container_width=True)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown('<h2 class="section-header">🎯 Career Recommendations</h2>', unsafe_allow_html=True)
        
        if submitted:
            if user_skills:
                # Create user input string
                user_input = f"{user_skills} {user_interests} {work_style} {education}"
                
                # Get recommendations
                with st.spinner("🔮 Analyzing your profile and finding the best career matches..."):
                    recommendations = get_recommendations(user_input, df, tfidf)
                
                if recommendations:
                    st.success(f"🎉 Found {len(recommendations)} career matches for you!")
                    
                    # Display recommendations
                    for i, rec in enumerate(recommendations, 1):
                        # Use columns for better layout
                        col_a, col_b = st.columns([3, 1])
                        
                        with col_a:
                            st.markdown(f"""
                            <div class="recommendation-card">
                                <h3>#{i} {rec['Job Title']}</h3>
                                <p><strong>💼 Work Style:</strong> {rec['Work Style']}</p>
                                <p><strong>🎓 Education:</strong> {rec['Minimum Education']}</p>
                                <p><strong>💰 Salary:</strong> {rec['Salary Range']}</p>
                                <p><strong>📈 Outlook:</strong> {rec['Job Outlook']}</p>
                                <p><strong>🏷️ Domain:</strong> {rec['Interest Domain']}</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        with col_b:
                            st.markdown(f'<div class="match-score">{rec["Match Score"]}%</div>', unsafe_allow_html=True)
                        
                        # Skills section
                        st.write("**🔧 Key Skills Required:**")
                        skills = rec['Skills'].split()
                        # Create columns for skills
                        skill_cols = st.columns(4)
                        for j, skill in enumerate(skills[:8]):  # Show first 8 skills
                            with skill_cols[j % 4]:
                                st.markdown(f'<div class="skill-tag">{skill}</div>', unsafe_allow_html=True)
                        
                        # Skills gap analysis
                        missing_skills = analyze_skills_gap(user_skills, rec['Skills'])
                        if missing_skills:
                            with st.expander("📚 Skills to Develop for This Career"):
                                st.write("Consider learning these skills to improve your match:")
                                for skill in missing_skills:
                                    st.write(f"• **{skill.title()}**")
                        
                        st.markdown("---")
                else:
                    st.warning("""
                    🤔 No strong matches found. Try adding more specific skills like:
                    - **Technical:** Python, SQL, JavaScript, HTML, CSS
                    - **Analytical:** Statistics, Machine Learning, Data Analysis  
                    - **Soft Skills:** Communication, Leadership, Problem Solving
                    """)
            
            else:
                st.warning("⚠️ Please enter your skills to get career recommendations.")
        
        else:
            # Welcome message
            st.info("""
            👋 **Welcome to the Career Path Recommender!**
            
            **To get started:**
            1. 📝 Fill out your profile in the sidebar
            2. 🔧 List your skills (both technical and soft skills)
            3. 🎯 Select your interests and preferences  
            4. 🔍 Click 'Find My Career Matches!'
            
            **Example skills to try:**
            - Python, SQL, Machine Learning, Statistics
            - HTML, CSS, JavaScript, Design
            - Communication, Leadership, Analysis, Problem Solving
            """)
    
    with col2:
        st.markdown('<h2 class="section-header">💡 Quick Tips</h2>', unsafe_allow_html=True)
        st.markdown("""
        **🎯 Career Search Tips:**
        
        • Focus on both technical AND soft skills
        • Update your skills regularly
        • Learn in-demand technologies
        
        **📈 Job Strategy:**
        • Network on LinkedIn
        • Build project portfolio  
        • Practice interviews
        
        **🚀 Career Growth:**
        • Set clear goals
        • Find mentors
        • Keep learning
        """)
        
        if submitted and user_skills:
            st.markdown('<h2 class="section-header">📊 Your Profile</h2>', unsafe_allow_html=True)
            skill_count = len([s for s in user_skills.split(',') if s.strip()])
            
            # Use metrics for better display
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Skills Listed", skill_count)
                st.metric("Experience", f"{experience} years")
            with col2:
                st.metric("Domain", user_interests)
                st.metric("Work Style", work_style)

if __name__ == "__main__":
    main()