import nltk
import pickle
import re
import streamlit as st
import pdfplumber
from sklearn.metrics.pairwise import cosine_similarity

# =====================
# NLTK setup
# =====================
nltk.download('punkt')
nltk.download('stopwords')

# =====================
# Load trained models
# =====================
clf = pickle.load(open('clf.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))

# =====================
# Category mapping
# =====================
category_mapping = {
    0: "Advocate", 1: "Arts", 2: "Automation Testing", 3: "Blockchain",
    4: "Business Analyst", 5: "Civil Engineer", 6: "Data Science",
    7: "Database", 8: "DevOps Engineer", 9: "DotNet Developer",
    10: "ETL Developer", 11: "Electrical Engineering", 12: "HR",
    13: "Hadoop", 14: "Health and Fitness", 15: "Java Developer",
    16: "Mechanical Engineer", 17: "Network Security Engineer",
    18: "Operations Manager", 19: "PMO", 20: "Python Developer",
    21: "SAP Developer", 22: "Sales", 23: "Testing", 24: "Web Designing"
}

# =====================
# Resume cleaning
# =====================
def clean_resume(text):
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'@\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()

# =====================
# Domain keywords
# =====================
domain_keywords = {
    "Data Science": ["data science", "machine learning", "deep learning", "nlp", "pandas", "numpy"],
    "Python Developer": ["python", "django", "flask", "fastapi"],
    "Java Developer": ["java", "spring", "hibernate"],
    "Web Designing": ["html", "css", "javascript", "react"],
    "DevOps Engineer": ["docker", "kubernetes", "aws", "ci cd"],
    "HR": ["recruitment", "hiring", "talent acquisition"]
}

def keyword_domain_scores(text):
    scores = {d: sum(1 for k in ks if k in text) for d, ks in domain_keywords.items()}
    total = sum(scores.values())
    if total == 0:
        return {"General / Fresher Resume": 100}
    return {
        d: round((c / total) * 100, 2)
        for d, c in sorted(scores.items(), key=lambda x: x[1], reverse=True) if c > 0
    }

# =====================
# Skills
# =====================
skill_set = [
    "python", "java", "machine learning", "data science", "deep learning",
    "nlp", "sql", "pandas", "numpy", "scikit", "tensorflow",
    "django", "flask", "react", "javascript", "docker", "aws", "linux"
]

def extract_skills(text):
    return list(set([s for s in skill_set if s in text]))

# =====================
# Resume–JD matching
# =====================
def resume_jd_match(resume_text, jd_text):
    vectors = tfidf.transform([resume_text, jd_text])
    score = cosine_similarity(vectors[0], vectors[1])[0][0]
    return round(score * 100, 2)

# =====================
# ATS Score Calculation
# =====================
def calculate_ats_score(match_percent, matched_skills, missing_skills, domain_score):
    similarity_score = match_percent * 0.5

    total_skills = len(matched_skills) + len(missing_skills)
    if total_skills == 0:
        skill_score = 15
    else:
        skill_score = (len(matched_skills) / total_skills) * 30

    domain_score_weighted = domain_score * 0.2

    ats_score = similarity_score + skill_score + domain_score_weighted
    return round(min(ats_score, 100), 2)

# =====================
# PDF extraction
# =====================
def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text() + " "
    return text

# =====================
# Streamlit App
# =====================
def main():
    st.title(" Resume Screening System")

    upload_file = st.file_uploader("Upload Resume (PDF / TXT)", type=["pdf", "txt"])

    if upload_file:
        resume_text = extract_text_from_pdf(upload_file) if upload_file.name.endswith(".pdf") \
            else upload_file.read().decode("utf-8", errors="ignore")

        cleaned_resume = clean_resume(resume_text)

        # ML prediction
        features = tfidf.transform([cleaned_resume])
        ml_category = category_mapping.get(clf.predict(features)[0], "Unknown")

        # Domain scores
        domain_scores = keyword_domain_scores(cleaned_resume)
        final_category = ml_category if ml_category != "Unknown" else list(domain_scores.keys())[0]

        st.success(f"Primary Resume Category: {final_category}")

        st.subheader("Domain Match Scores")
        for d, s in domain_scores.items():
            st.progress(s / 100)
            st.write(f"{d}: {s}%")

        # =====================
        # JD Matching
        # =====================
        st.subheader("Resume vs Job Description Matching")
        jd_text = st.text_area("Paste Job Description here", height=200)

        if jd_text:
            jd_clean = clean_resume(jd_text)
            match = resume_jd_match(cleaned_resume, jd_clean)

            resume_skills = extract_skills(cleaned_resume)
            jd_skills = extract_skills(jd_clean)

            matched = list(set(resume_skills) & set(jd_skills))
            missing = list(set(jd_skills) - set(resume_skills))

            if match >= 70:
                st.success(f"Resume–JD Match: {match}% (Strong Match)")
            elif match >= 40:
                st.warning(f"Resume–JD Match: {match}% (Average Match)")
            else:
                st.error(f"Resume–JD Match: {match}% (Weak Match)")

            st.progress(match / 100)

            st.write("✅ Matched Skills:", matched if matched else "None")
            st.write("❌ Missing Skills:", missing if missing else "None")

            # =====================
            # ATS Score
            # =====================
            top_domain_score = list(domain_scores.values())[0]
            ats_score = calculate_ats_score(match, matched, missing, top_domain_score)

            st.subheader("ATS Compatibility Score")

            if ats_score >= 80:
                st.success(f"ATS Score: {ats_score} / 100 (Excellent – Interview Ready)")
            elif ats_score >= 60:
                st.warning(f"ATS Score: {ats_score} / 100 (Good – Minor Improvements Needed)")
            else:
                st.error(f"ATS Score: {ats_score} / 100 (Low – Resume Needs Improvement)")

            st.progress(ats_score / 100)

            # =====================
            # Suggestions & Roadmap
            # =====================
            st.subheader("Resume Improvement Suggestions")
            if missing:
                for skill in missing:
                    st.write(f"- Add projects or experience related to **{skill}**")
            else:
                st.write("Your resume matches the JD very well!")

           # st.subheader("Suggested Learning Roadmap")
            for skill in missing:
                st.write(f"📘 {skill} → Learn basics → Build project → Add to resume")

# =====================
if __name__ == "__main__":
    main()
