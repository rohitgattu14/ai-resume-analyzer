# AI Resume Analyzer

Live Demo: https://ai-resume-analyzerrohit.streamlit.app/

 GitHub Repository: https://github.com/rohitgattu14/ai-resume-analyzer


## Overview

AI Resume Analyzer is an ATS (Applicant Tracking System) inspired application that analyzes resumes using Natural Language Processing (NLP) and Transformer-based techniques. The system compares resumes with job descriptions, extracts relevant keywords, identifies matched and missing skills, and generates an ATS compatibility score.

The application helps job seekers optimize their resumes by providing actionable feedback and improving alignment with job requirements.

---

## Features

* Resume Upload (PDF/TXT)
* Job Description Analysis
* NLP-Based Resume Processing
* Keyword Extraction
* Matched & Missing Keyword Detection
* ATS Score Generation
* Skills Identification
* Resume Quality Assessment
* Interactive Web Interface using Streamlit

---

## Tech Stack

### Programming Language

* Python

### Libraries & Frameworks

* Streamlit
* spaCy
* NLTK
* Scikit-learn
* Transformers
* PDFPlumber
* RAKE-NLTK

### NLP Techniques

* Tokenization
* Keyword Extraction
* TF-IDF
* Resume Matching
* Transformer-Based Text Analysis

---

## Project Workflow

### Step 1: Resume Upload

Users upload resumes in PDF or TXT format.

### Step 2: Text Extraction

Resume content is extracted using PDFPlumber.

### Step 3: NLP Processing

The system performs text preprocessing, tokenization, entity recognition, and keyword extraction.

### Step 4: Job Description Matching

Resume content is compared against the provided job description.

### Step 5: Keyword Analysis

The application identifies matched keywords and missing keywords.

### Step 6: ATS Score Calculation

An ATS score is generated based on resume structure, skills, keywords, and content quality.

### Step 7: Result Generation

Users receive:

* ATS Score
* Matched Keywords
* Missing Keywords
* Skill Analysis
* Resume Improvement Suggestions

---

## Project Structure

```text
AI-Resume-Analyzer/
│
├── app.py
├── requirements.txt
├── resume_samples/
├── screenshots/
├── README.md
└── assets/
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/rohitgattu14/ai-resume-analyzer.git
cd ai-resume-analyzer
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
streamlit run app.py
```

---

## Sample Output

The system provides:

* ATS Compatibility Score
* Resume Match Percentage
* Extracted Skills
* Matched Keywords
* Missing Keywords
* Resume Strength Analysis

---

## Future Enhancements

* Advanced Resume Parsing
* Multiple Resume Comparison
* Resume Recommendation Engine
* Generative AI-Based Resume Suggestions
* Cloud Deployment on AWS

---

## Author

Gattu Sai Rohit

GitHub: https://github.com/rohitgattu14

LinkedIn: Add your LinkedIn profile URL here
