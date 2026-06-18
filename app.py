import streamlit as st
import pdfplumber
import re
import nltk
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from rake_nltk import Rake

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ── Page config ───────────────────────────────────────────
st.set_page_config(
    page_title="Resume Analyzer AI",
    page_icon="🧠",
    layout="wide"
)

# ── CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Sora:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }
.stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); min-height: 100vh; }
.hero-title {
    font-family: 'Sora', sans-serif; font-size: 2.6rem; font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-align: center; margin-bottom: 0.3rem;
}
.hero-sub { text-align: center; color: #94a3b8; font-size: 1rem; margin-bottom: 2rem; }
.analysis-card {
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px; padding: 1.4rem 1.6rem; margin-bottom: 1rem;
}
.card-title {
    font-family: 'Sora', sans-serif; font-size: 0.75rem; font-weight: 600;
    letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 0.8rem;
}
.chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 0.5rem; }
.chip { padding: 4px 14px; border-radius: 20px; font-size: 0.78rem; font-weight: 500; display: inline-block; }
.chip-purple { background: rgba(167,139,250,0.2); color: #a78bfa; border: 1px solid rgba(167,139,250,0.3); }
.chip-blue   { background: rgba(96,165,250,0.2);  color: #60a5fa; border: 1px solid rgba(96,165,250,0.3); }
.chip-green  { background: rgba(52,211,153,0.2);  color: #34d399; border: 1px solid rgba(52,211,153,0.3); }
.chip-amber  { background: rgba(251,191,36,0.2);  color: #fbbf24; border: 1px solid rgba(251,191,36,0.3); }
.chip-red    { background: rgba(248,113,113,0.2); color: #f87171; border: 1px solid rgba(248,113,113,0.3); }
.strength-item {
    display: flex; align-items: flex-start; gap: 10px; padding: 8px 0;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    color: #e2e8f0; font-size: 0.88rem; line-height: 1.5;
}
.strength-item:last-child { border-bottom: none; }
.prog-label { display: flex; justify-content: space-between; font-size: 0.82rem; color: #cbd5e1; margin-bottom: 4px; }
.prog-bg { height: 8px; background: rgba(255,255,255,0.1); border-radius: 4px; margin-bottom: 12px; overflow: hidden; }
.prog-fill { height: 8px; border-radius: 4px; }
.score-ring {
    width: 140px; height: 140px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-family: 'Sora', sans-serif; font-size: 2.2rem; font-weight: 700;
    color: white; margin: auto; box-shadow: 0 0 40px rgba(167,139,250,0.4);
}
.glowing-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(167,139,250,0.5), transparent);
    margin: 2rem 0;
}
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
    color: white !important; border: none !important; border-radius: 12px !important;
    padding: 0.7rem 2rem !important; font-weight: 600 !important;
    font-size: 1rem !important; width: 100% !important;
}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════
# LOAD SPACY (cached)
# ════════════════════════════════════════════════════════
@st.cache_resource
def load_nlp():
    return spacy.load("en_core_web_sm")


# ════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════════════════════════════

def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text.strip()


def extract_email(text):
    match = re.findall(r'[\w\.-]+@[\w\.-]+\.\w+', text)
    return match[0] if match else "Not found"


def extract_phone(text):
    match = re.findall(r'[\+\(]?[1-9][0-9 .\-\(\)]{8,}[0-9]', text)
    return match[0] if match else "Not found"


def extract_linkedin(text):
    match = re.findall(r'linkedin\.com/in/[\w\-]+', text, re.IGNORECASE)
    return match[0] if match else "Not found"


def extract_sections(text):
    sections = {}
    patterns = {
        "summary":    r'(summary|objective|profile|about me)(.*?)(experience|education|skills|$)',
        "experience": r'(experience|work history|employment)(.*?)(education|skills|projects|$)',
        "education":  r'(education|academic|qualification)(.*?)(skills|experience|projects|certifications|$)',
        "skills":     r'(skills|technologies|competencies|expertise)(.*?)(experience|education|projects|$)',
    }
    for sec, pat in patterns.items():
        m = re.search(pat, text, re.IGNORECASE | re.DOTALL)
        sections[sec] = m.group(2).strip()[:800] if m else ""
    return sections


def run_ner(text, nlp):
    doc = nlp(text[:5000])
    entities = {"PERSON": [], "ORG": [], "GPE": []}
    for ent in doc.ents:
        if ent.label_ in entities:
            name = ent.text.strip()
            if name and name not in entities[ent.label_]:
                entities[ent.label_].append(name)
    return entities


def extract_keywords_rake(text, top_n=25):
    r = Rake()
    r.extract_keywords_from_text(text[:3000])
    phrases = r.get_ranked_phrases()
    cleaned = [p for p in phrases if len(p.split()) <= 3 and len(p) > 2]
    return cleaned[:top_n]


def extract_keywords_tfidf(text, top_n=20):
    sentences = [s.strip() for s in text.split('\n') if len(s.strip()) > 20]
    if len(sentences) < 2:
        return []
    try:
        vec = TfidfVectorizer(max_features=top_n, stop_words='english', ngram_range=(1,2))
        vec.fit_transform(sentences)
        return list(vec.get_feature_names_out())
    except Exception:
        return []


TECH_SKILLS = [
    "python","java","javascript","typescript","react","angular","vue","node",
    "sql","mongodb","postgresql","mysql","aws","azure","gcp","docker",
    "kubernetes","git","linux","tensorflow","pytorch","scikit-learn","pandas",
    "numpy","html","css","rest api","machine learning","deep learning","nlp",
    "data analysis","tableau","power bi","figma","photoshop","excel","c++",
    "c#","ruby","php","swift","kotlin","flutter","django","flask","fastapi",
    "spring","graphql","redis","hadoop","spark","scala","r programming",
    "bash","matlab","opencv","selenium","jenkins","terraform","ansible"
]

SOFT_SKILLS = [
    "leadership","communication","teamwork","problem solving","critical thinking",
    "time management","adaptability","creativity","collaboration","project management",
    "analytical","detail oriented","self motivated","organized","strategic thinking",
    "negotiation","mentoring","presentation","decision making","conflict resolution"
]

def extract_skill_categories(text):
    text_lower = text.lower()
    technical = [s for s in TECH_SKILLS if s in text_lower]
    soft      = [s for s in SOFT_SKILLS if s in text_lower]
    return technical, soft


def compute_score(sections, keywords, tech_skills, soft_skills, entities, email, phone, linkedin):
    score = 0
    if sections.get("summary"):    score += 12
    if sections.get("experience"): score += 22
    if sections.get("education"):  score += 15
    if sections.get("skills"):     score += 12
    score += min(len(tech_skills) * 2, 16)
    score += min(len(soft_skills) * 1, 6)
    score += min(len(keywords), 10)
    if "@" in email:                score += 3
    if phone != "Not found":        score += 2
    if linkedin != "Not found":     score += 2
    if entities.get("ORG"):         score += 3
    if entities.get("PERSON"):      score += 2
    return min(int(score), 100)


def grade(score):
    if score >= 85: return "A", "#34d399"
    if score >= 70: return "B+", "#60a5fa"
    if score >= 55: return "B", "#fbbf24"
    if score >= 40: return "C", "#fb923c"
    return "D", "#f87171"


def compute_section_scores(sections, clf_hints):
    return {
        "Summary":    min(int(bool(sections["summary"]) * 60 + clf_hints.get("summary", 0)), 100),
        "Experience": min(int(bool(sections["experience"]) * 55 + clf_hints.get("experience", 0)), 100),
        "Education":  min(int(bool(sections["education"]) * 60 + clf_hints.get("education", 0)), 100),
        "Skills":     min(int(bool(sections["skills"]) * 55 + clf_hints.get("skills", 0)), 100),
    }


# ════════════════════════════════════════════════════════
# MAIN UI
# ════════════════════════════════════════════════════════

st.markdown('<div class="hero-title">🧠 Resume Analyzer AI</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">100% Local · Powered by spaCy + RAKE + TF-IDF · No API key · No GPU needed</div>', unsafe_allow_html=True)
st.markdown('<div class="glowing-divider"></div>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 1])
with col1:
    st.markdown("#### 📄 Upload Resume")
    uploaded_file = st.file_uploader("Resume PDF or TXT", type=["pdf","txt"], label_visibility="collapsed")
    if uploaded_file:
        st.success(f"✅ Loaded: **{uploaded_file.name}**")

with col2:
    st.markdown("#### 💼 Job Description *(optional)*")
    job_desc = st.text_area("Paste job description", height=130,
                             placeholder="Paste a job description to get keyword match score...",
                             label_visibility="collapsed")

st.markdown("")
analyze_btn = st.button("🔍 Analyze Resume Now")

if analyze_btn:
    if not uploaded_file:
        st.error("Please upload a resume file first.")
        st.stop()

    with st.spinner("📄 Reading resume..."):
        if uploaded_file.name.endswith(".pdf"):
            resume_text = extract_text_from_pdf(uploaded_file)
        else:
            resume_text = uploaded_file.read().decode("utf-8", errors="ignore")

    if not resume_text.strip():
        st.error("Could not extract text. Try a text-based PDF or .txt file.")
        st.stop()

    with st.spinner("🧠 Running NLP analysis..."):
        nlp      = load_nlp()
        sections = extract_sections(resume_text)
        entities = run_ner(resume_text, nlp)
        keywords_rake  = extract_keywords_rake(resume_text)
        keywords_tfidf = extract_keywords_tfidf(resume_text)
        all_keywords   = list(dict.fromkeys(keywords_rake + keywords_tfidf))[:25]
        tech_skills, soft_skills = extract_skill_categories(resume_text)
        email    = extract_email(resume_text)
        phone    = extract_phone(resume_text)
        linkedin = extract_linkedin(resume_text)

        clf_hints = {
            "summary":    len(sections["summary"].split()) * 0.4,
            "experience": len(sections["experience"].split()) * 0.3,
            "education":  len(sections["education"].split()) * 0.5,
            "skills":     len(tech_skills) * 2,
        }
        section_scores = compute_section_scores(sections, clf_hints)
        score = compute_score(sections, all_keywords, tech_skills, soft_skills, entities, email, phone, linkedin)
        grade_label, grade_color = grade(score)

    # JD matching
    jd_keywords, matched, missing, jd_pct = [], [], [], 0
    if job_desc.strip():
        jd_keywords = extract_keywords_rake(job_desc) + extract_keywords_tfidf(job_desc)
        jd_keywords = list(dict.fromkeys(jd_keywords))[:30]
        resume_lower = resume_text.lower()
        matched = [k for k in jd_keywords if k.lower() in resume_lower]
        missing = [k for k in jd_keywords if k.lower() not in resume_lower]
        jd_pct  = int(len(matched) / len(jd_keywords) * 100) if jd_keywords else 0

    st.markdown('<div class="glowing-divider"></div>', unsafe_allow_html=True)

    # ── ROW 1: Score + Overview + Stats
    r1, r2, r3 = st.columns([1, 1.8, 1])

    with r1:
        st.markdown(f"""
        <div style="text-align:center; padding:1.5rem 0;">
            <div class="score-ring" style="background: conic-gradient({grade_color} {score*3.6}deg, rgba(255,255,255,0.08) 0deg);">
                {score}
            </div>
            <div style="color:#94a3b8; font-size:0.8rem; text-transform:uppercase; letter-spacing:0.1em; margin-top:10px">Overall Score</div>
            <div style="color:white; font-family:'Sora',sans-serif; font-size:1.6rem; font-weight:700;">Grade {grade_label}</div>
        </div>
        """, unsafe_allow_html=True)

    with r2:
        name = entities["PERSON"][0] if entities["PERSON"] else "Not detected"
        org  = entities["ORG"][0]    if entities["ORG"]    else "Not detected"
        loc  = entities["GPE"][0]    if entities["GPE"]    else "Not detected"
        exp_snippet = (sections["experience"] or sections["summary"] or resume_text)[:250]
        exp_snippet = exp_snippet.replace("\n", " ")
        st.markdown(f"""
        <div class="analysis-card">
            <div class="card-title" style="color:#a78bfa">👤 Candidate Overview</div>
            <div style="color:white; font-family:'Sora',sans-serif; font-size:1.3rem; font-weight:600; margin-bottom:8px">{name}</div>
            <div style="color:#94a3b8; font-size:0.85rem; margin-bottom:12px">📍 {loc} &nbsp;·&nbsp; 🏢 {org}</div>
            <div style="color:#cbd5e1; font-size:0.85rem; line-height:1.6">{exp_snippet}...</div>
        </div>
        """, unsafe_allow_html=True)

    with r3:
        ats = min(score + 5, 100)
        st.markdown(f"""
        <div class="analysis-card">
            <div class="card-title" style="color:#60a5fa">📊 Quick Stats</div>
            <div class="prog-label"><span>ATS Score</span><span>{ats}%</span></div>
            <div class="prog-bg"><div class="prog-fill" style="width:{ats}%; background:linear-gradient(90deg,#7c3aed,#60a5fa)"></div></div>
            {"" if not job_desc else f'<div class="prog-label"><span>Job Match</span><span>{jd_pct}%</span></div><div class="prog-bg"><div class="prog-fill" style="width:{jd_pct}%; background:linear-gradient(90deg,#059669,#34d399)"></div></div>'}
            <div class="card-title" style="color:#60a5fa; margin-top:0.8rem">Contact Info</div>
            <div style="font-size:0.82rem; color:#94a3b8; line-height:2">
                {"✅" if "@" in email else "❌"} {email}<br>
                {"✅" if phone != "Not found" else "❌"} {phone}<br>
                {"✅" if linkedin != "Not found" else "❌"} {linkedin}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── ROW 2: Section scores
    st.markdown("#### 📈 Section Breakdown")
    icons_map  = {"Summary":"📝","Experience":"💼","Education":"🎓","Skills":"🧩"}
    colors_map = {"Summary":"#a78bfa","Experience":"#60a5fa","Education":"#34d399","Skills":"#fbbf24"}
    sec_cols   = st.columns(4)
    for i, (sec, val) in enumerate(section_scores.items()):
        found = bool(sections[sec.lower()])
        with sec_cols[i]:
            st.markdown(f"""
            <div class="analysis-card" style="text-align:center; padding:1.2rem;">
                <div style="font-size:1.6rem">{icons_map[sec]}</div>
                <div style="color:{colors_map[sec]}; font-family:'Sora',sans-serif; font-size:1.5rem; font-weight:700">{val}</div>
                <div style="color:#94a3b8; font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em">{sec}</div>
                <div style="color:{'#34d399' if found else '#f87171'}; font-size:0.75rem">{"✅ Found" if found else "❌ Missing"}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── ROW 3: Skills
    st.markdown("#### 🧩 Skills Detected")
    sk1, sk2, sk3 = st.columns(3)

    with sk1:
        chips = "".join([f'<span class="chip chip-purple">{s.title()}</span>' for s in tech_skills[:18]])
        st.markdown(f'<div class="analysis-card"><div class="card-title" style="color:#a78bfa">⚙️ Technical Skills ({len(tech_skills)})</div><div class="chip-row">{chips or "<span style=color:#64748b>None detected</span>"}</div></div>', unsafe_allow_html=True)

    with sk2:
        chips = "".join([f'<span class="chip chip-blue">{s.title()}</span>' for s in soft_skills[:12]])
        st.markdown(f'<div class="analysis-card"><div class="card-title" style="color:#60a5fa">🤝 Soft Skills ({len(soft_skills)})</div><div class="chip-row">{chips or "<span style=color:#64748b>None detected</span>"}</div></div>', unsafe_allow_html=True)

    with sk3:
        orgs  = entities.get("ORG", [])[:12]
        chips = "".join([f'<span class="chip chip-green">{o}</span>' for o in orgs])
        st.markdown(f'<div class="analysis-card"><div class="card-title" style="color:#34d399">🏢 Companies / Orgs</div><div class="chip-row">{chips or "<span style=color:#64748b>None detected</span>"}</div></div>', unsafe_allow_html=True)

    # ── ROW 4: Keywords
    st.markdown("#### 🔑 NLP Keywords")
    kw1, kw2 = st.columns(2)

    with kw1:
        chips = "".join([f'<span class="chip chip-green">{k}</span>' for k in all_keywords[:20]])
        st.markdown(f'<div class="analysis-card"><div class="card-title" style="color:#34d399">✅ Keywords Extracted (RAKE + TF-IDF)</div><div class="chip-row">{chips}</div></div>', unsafe_allow_html=True)

    with kw2:
        if job_desc.strip():
            m_chips = "".join([f'<span class="chip chip-green">{k}</span>' for k in matched[:15]])
            x_chips = "".join([f'<span class="chip chip-red">{k}</span>'   for k in missing[:15]])
            st.markdown(f'<div class="analysis-card"><div class="card-title" style="color:#60a5fa">💼 JD Matched Keywords</div><div class="chip-row">{m_chips or "<span style=color:#64748b>None matched</span>"}</div><div class="card-title" style="color:#f87171; margin-top:1rem">❌ Missing Keywords</div><div class="chip-row">{x_chips or "<span style=color:#34d399>All covered!</span>"}</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="analysis-card"><div class="card-title" style="color:#64748b">💼 JD Match</div><div style="color:#64748b; font-size:0.85rem">Paste a job description above to see keyword matching.</div></div>', unsafe_allow_html=True)

    # ── ROW 5: Strengths & Improvements
    st.markdown("#### ✅ Strengths & Improvements")
    imp1, imp2 = st.columns(2)

    strengths_list = []
    if sections["experience"]:        strengths_list.append("Has a dedicated experience section")
    if sections["education"]:         strengths_list.append("Education section clearly present")
    if sections["skills"]:            strengths_list.append("Skills section listed")
    if len(tech_skills) >= 5:         strengths_list.append(f"{len(tech_skills)} technical skills detected")
    if len(soft_skills) >= 3:         strengths_list.append(f"{len(soft_skills)} soft skills found")
    if "@" in email:                  strengths_list.append("Email contact info present")
    if entities["ORG"]:               strengths_list.append(f"Work at {len(entities['ORG'])} organisation(s) detected")
    if len(all_keywords) >= 10:       strengths_list.append("Strong keyword density for ATS")
    if linkedin != "Not found":       strengths_list.append("LinkedIn profile included")

    improvements_list = []
    if not sections["summary"]:       improvements_list.append("Add a professional summary / objective section")
    if len(tech_skills) < 5:          improvements_list.append("Add more technical skills to your skills section")
    if phone == "Not found":          improvements_list.append("Include a phone number in contact info")
    if linkedin == "Not found":       improvements_list.append("Add your LinkedIn profile URL")
    if len(all_keywords) < 10:        improvements_list.append("Use more industry-relevant keywords throughout")
    if not entities["ORG"]:           improvements_list.append("Mention company / organisation names clearly")
    if score < 70:                    improvements_list.append("Add quantified achievements (numbers, percentages, impact)")
    if not sections["skills"]:        improvements_list.append("Add a dedicated Skills section")

    with imp1:
        items = "".join([f'<div class="strength-item"><span style="color:#34d399">✦</span><span>{s}</span></div>' for s in strengths_list])
        st.markdown(f'<div class="analysis-card"><div class="card-title" style="color:#34d399">✅ Strengths</div>{items or "<span style=color:#64748b>Add more detail to detect strengths</span>"}</div>', unsafe_allow_html=True)

    with imp2:
        items = "".join([f'<div class="strength-item"><span style="color:#fbbf24">→</span><span>{s}</span></div>' for s in improvements_list])
        st.markdown(f'<div class="analysis-card"><div class="card-title" style="color:#fbbf24">🚀 Improvements</div>{items or "<span style=color:#34d399>Great resume!</span>"}</div>', unsafe_allow_html=True)

    # ── ROW 6: Raw text preview
    with st.expander("📄 View Extracted Resume Sections"):
        for sec_name, sec_text in sections.items():
            if sec_text:
                st.markdown(f"**{sec_name.upper()}**")
                st.text(sec_text[:600])
                st.divider()

    st.markdown('<div class="glowing-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div style="text-align:center; color:#475569; font-size:0.8rem; padding-bottom:2rem">Powered by spaCy · RAKE · TF-IDF · 100% Local · No GPU needed</div>', unsafe_allow_html=True)