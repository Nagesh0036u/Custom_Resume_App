from flask import Flask, render_template, request
import re
import fitz  # PyMuPDF
import docx
from sentence_transformers import SentenceTransformer, util

app = Flask(__name__)

# Load the Deep Learning model
print("Loading Transformer Model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model Ready!")

# Broad industry skill vocabulary bank
SKILLS_BANK = [
    'python', 'java', 'c++', 'c#', 'javascript', 'typescript', 'html', 'css', 
    'react', 'node', 'flask', 'django', 'fastapi', 'spring boot', 'angular',
    'machine learning', 'artificial intelligence', 'data science', 'deep learning',
    'nlp', 'computer vision', 'tensorflow', 'pytorch', 'scikit-learn', 'opencv', 'mediapipe',
    'sql', 'mysql', 'postgresql', 'mongodb', 'firebase', 'oracle', 'nosql',
    'aws', 'azure', 'gcp', 'cloud', 'devops', 'docker', 'kubernetes', 'git', 'github',
    'cyber security', 'linux', 'excel', 'tableau', 'powerbi', 'statistics', 'dsa'
]

def extract_text_from_file(file):
    filename = file.filename.lower()
    text = ""
    try:
        if filename.endswith('.pdf'):
            file_bytes = file.read()
            pdf_document = fitz.open(stream=file_bytes, filetype="pdf")
            for page_num in range(len(pdf_document)):
                page = pdf_document.load_page(page_num)
                text += page.get_text("text") + " "
        elif filename.endswith('.docx'):
            doc = docx.Document(file)
            for para in doc.paragraphs:
                text += para.text + " "
        else:
            text = file.read().decode('utf-8', errors='ignore')
    except Exception as e:
        print(f"Error reading file: {e}")
    return text

def parse_skills_gap(jd_text, resume_text):
    jd_lower = jd_text.lower()
    resume_lower = resume_text.lower()
    
    # Extract skills demanded by the job
    required = [skill for skill in SKILLS_BANK if skill in jd_lower]
    
    # If no skills found, give a default list so it never shows blank
    if not required:
        required = ['python', 'git', 'sql', 'dsa']
        
    has_skills = []
    missing_skills = []
    
    for skill in required:
        if skill in resume_lower:
            has_skills.append(skill.upper())
        else:
            missing_skills.append(skill.upper())
            
    return has_skills, missing_skills

@app.route('/', methods=['GET', 'POST'])
def index():
    match_score = None
    has_list = []
    missing_list = []
    user_role = 'hr' # Default selection
    
    if request.method == 'POST':
        user_role = request.form.get('user_role', 'hr')
        jd_file = request.files.get('job_desc_file')
        resume_file = request.files.get('resume_file')
        
        if jd_file and resume_file:
            jd_text = extract_text_from_file(jd_file)
            resume_text = extract_text_from_file(resume_file)
            
            if len(jd_text.strip()) > 10 and len(resume_text.strip()) > 10:
                # 1. AI Deep Learning Percentage Match
                jd_embedding = model.encode(jd_text, convert_to_tensor=True)
                resume_embedding = model.encode(resume_text, convert_to_tensor=True)
                cosine_score = util.cos_sim(jd_embedding, resume_embedding)
                match_score = round(max(0.0, min(100.0, cosine_score.item() * 100)), 2)
                
                # 2. Skill Mapping Data
                has_list, missing_list = parse_skills_gap(jd_text, resume_text)
            else:
                match_score = 0.0

    return render_template('index.html', match_score=match_score, has_list=has_list, missing_list=missing_list, user_role=user_role)

if __name__ == '__main__':
    app.run(debug=True)