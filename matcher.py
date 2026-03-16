import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Read resume
with open("resume.txt", "r") as file:
    resume = file.read().lower()

# Read job description
with open("job_description.txt", "r") as file:
    job_desc = file.read().lower()

# Clean punctuation
resume_clean = re.sub(r"[^\w\s]", "", resume)
job_clean = re.sub(r"[^\w\s]", "", job_desc)

# TF-IDF similarity
vectorizer = TfidfVectorizer(stop_words="english")
vectors = vectorizer.fit_transform([resume_clean, job_clean])

similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
match_score = round(similarity * 100, 2)

print("\nResume Match Score:", match_score, "%")

# Skill database
skills = [
    "python", "c++", "java", "sql", "machine learning",
    "data structures", "aws", "docker", "react",
    "node", "linux"
]

resume_skills = []
job_skills = []

for skill in skills:
    if skill in resume_clean:
        resume_skills.append(skill)

    if skill in job_clean:
        job_skills.append(skill)

matched = set(resume_skills).intersection(job_skills)
missing = set(job_skills) - set(resume_skills)

print("\nMatched Skills:")
for skill in matched:
    print(skill)

print("\nMissing Skills:")
for skill in missing:
    print(skill)

# Show top important words from job description

feature_names = vectorizer.get_feature_names_out()
job_vector = vectors.toarray()[1]

word_scores = list(zip(feature_names, job_vector))

# Sort by importance
word_scores.sort(key=lambda x: x[1], reverse=True)

print("\nTop Keywords in Job Description:")
for word, score in word_scores[:5]:
    print(word)