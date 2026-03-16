# Resume Keyword Matcher

An AI/NLP based tool that compares a resume with a job description and calculates how well the resume matches the job requirements.

## Features
- Calculates resume match score
- Extracts matched skills
- Identifies missing skills
- Shows top keywords from job description

## Technologies Used
- Python
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Cosine Similarity

## How It Works
1. Reads resume and job description text files
2. Converts text into TF-IDF vectors
3. Computes cosine similarity
4. Displays match score and skill analysis

## Files
- `matcher.py` → main program
- `resume.txt` → sample resume
- `job_description.txt` → sample job description

## Run the Project

```bash
python matcher.py
