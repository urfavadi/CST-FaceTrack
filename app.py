import cv2, numpy as np, os, base64, csv, shutil
from flask import Flask, render_template, request, redirect, url_for, jsonify, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

app = Flask(__name__)
# Database Version 10 para fresh start
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///facetrack_v10.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# --- DATABASE MODEL ---
class Student(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100))
    course = db.Column(db.String(50))
    year = db.Column(db.String(10))
    section = db.Column(db.String(10))
    is_enrolled = db.Column(db.Boolean, default=False)

# --- FACE RECOGNITION LOGIC ---
def get_trained_recognizer():
    path = 'datasets'
    if not os.path.exists(path) or not os.listdir(path): return None
    rec = cv2.face.LBPHFaceRecognizer_create()
    faces, ids = [], []
    for f in os.listdir(path):
        if f.endswith('.jpg'):
            try:
                img = cv2.imread(os.path.join(path, f), cv2.IMREAD_GRAYSCALE)
                faces.append(cv2.resize(img, (200, 200)))
                ids.append(int(f.split('.')[1]))
            except: continue
    if not faces: return None
    rec.train(faces, np.array(ids))
    return rec

# --- PWA & STATIC ROUTES ---
@app.route('/manifest.json')
def serve_manifest():
    return send_from_directory('static', 'manifest.json')

# --- MAIN ROUTES ---
@app.route('/')
def index():
    os.makedirs('attendance_logs', exist_ok=True)
    events = [d for d in os.listdir('attendance_logs') if os.path.isdir(os.path.join('attendance_logs', d))]
    return render_template('index.html', events=events)

@app.route('/create_event', methods=['POST'])
def create_event():
    name = request.form.get('event_name').strip().upper()
    if name: os.makedirs(os.path.join('attendance_logs', name), exist_ok=True)
    return redirect(url_for('index'))

@app.route('/delete_event/<name>')
def delete_event(name):
    path = os.path.join('attendance_logs', name)
    if os.path.exists(path): shutil.rmtree(path)
    return redirect(url_for('index'))

@app.route('/students')
def students():
    return render_template('students.html', students=Student.query.all())

@app.route('/add_student_info', methods=['POST'])
def add_student_info():
    new_s = Student(name=request.form.get('name').upper(), course=request.form.get('course').upper(),
                    year=request.form.get('year'), section=request.form.get('section').upper())
    db.session.add(new_s)
    db.session.commit()
    return redirect(url_for('students'))

@app.route('/delete_student/<int:id>')
def delete_student(id):
    s = Student.query.get(id)
    if s:
        db.session.delete(s)
        db.session.commit()
        path = 'datasets'
        if os.path.exists(path):
            for f in os.listdir(path):
                if f.startswith(f"User.{id}."): os.remove(os.path.join(path, f))
    return redirect(url_for('students'))

# --- API ENDPOINTS ---
@app.route('/api/enroll_multi_face', methods=['POST'])
def enroll_multi_face():
    data = request.get_json()
    sid = data['id']
    images = data['images']
    os.makedirs('datasets', exist_ok=True)
    rec = get_trained_recognizer()
    
    for idx, img_b64 in enumerate(images):
        img_data = base64.b64decode(img_b64.split(",")[1])
        nparr = np.frombuffer(img_data, np.uint8)
        gray = cv2.resize(cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE), (200, 200))
        
        if idx == 0 and rec:
            label, confidence = rec.predict(gray)
            if confidence < 45 and str(label) != str(sid):
                ex = Student.query.get(label)
                return jsonify({"success": False, "error": f"FACE MATCH: Similar to {ex.name}"})
        
        cv2.imwrite(f"datasets/User.{sid}.{idx}.jpg", gray)
    
    s = Student.query.get(sid)
    s.is_enrolled = True
    db.session.commit()
    return jsonify({"success": True})

@app.route('/api/identify_face', methods=['POST'])
def identify_face():
    data = request.get_json()
    img_data = base64.b64decode(data['image'].split(",")[1])
    nparr = np.frombuffer(img_data, np.uint8)
    gray = cv2.resize(cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE), (200, 200))
    rec = get_trained_recognizer()
    if rec:
        label, conf = rec.predict(gray)
        if conf < 65:
            s = Student.query.get(label)
            if s: return jsonify({"success": True, "id": s.id, "name": s.name, "course": s.course, "year": s.year, "section": s.section})
    return jsonify({"success": False})

@app.route('/api/save_attendance', methods=['POST'])
def save_attendance():
    data = request.get_json()
    s = Student.query.get(data['id'])
    if s:
        folder = os.path.join('attendance_logs', data['event'], s.course)
        os.makedirs(folder, exist_ok=True)
        file_path = os.path.join(folder, f"{s.year}-{s.section}.csv")
        exists = os.path.exists(file_path)
        with open(file_path, 'a', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            if not exists: w.writerow(["Name", "Date", "Time"])
            w.writerow([s.name, datetime.now().strftime("%Y-%m-%d"), datetime.now().strftime("%I:%M %p")])
        return jsonify({"success": True})
    return jsonify({"success": False})

@app.route('/event/<event_name>')
def event_details(event_name):
    base = os.path.join('attendance_logs', event_name)
    structure = {}
    if os.path.exists(base):
        for course in os.listdir(base):
            c_path = os.path.join(base, course)
            if os.path.isdir(c_path):
                structure[course] = [f.replace('.csv', '') for f in os.listdir(c_path) if f.endswith('.csv')]
    return render_template('event_details.html', event_name=event_name, structure=structure)

@app.route('/history')
def view_history():
    event = request.args.get('event')
    course = request.args.get('course')
    section = request.args.get('section')
    path = os.path.join('attendance_logs', event, course, f"{section}.csv")
    logs = []
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f: logs = list(csv.DictReader(f))
    return render_template('attendance_history.html', logs=logs, event=event, section=section)

if __name__ == '__main__':
    with app.app_context(): db.create_all()
    app.run(host='0.0.0.0', port=5000, debug=True)