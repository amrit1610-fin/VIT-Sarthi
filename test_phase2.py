# test_phase2.py
import requests
import json
from sqlalchemy.orm import Session
from app.db.session import engine
from app.db.models import Student, Phase1Baseline

def seed_test_data():
    """Silently seeds the SQLite database with Phase 1 prerequisites to keep production API logic clean."""
    with Session(engine) as db:
        # Inject the student record if it doesn't exist
        if not db.query(Student).filter_by(id="DEMO-001").first():
            db.add(Student(
                id="DEMO-001", state="Delhi", board="CBSE", 
                school_type="Private", learning_style="Visual"
            ))
        
        # Inject the baseline ML scores from Day 1
        if not db.query(Phase1Baseline).filter_by(student_id="DEMO-001").first():
            db.add(Phase1Baseline(
                student_id="DEMO-001", 
                math_score=82.0, physics_score=65.0, cs_score=91.0,
                risk_probability=0.2285, risk_category="Safe", 
                shap_reasoning="{}"
            ))
        db.commit()

def test_phase_2():
    print("==================================================")
    print("📈 INITIATING PHASE 2: DYNAMIC MID-SEM MONITORING")
    print("==================================================")
    
    print("[*] Seeding database with Phase 1 prerequisite data...")
    seed_test_data()
    
    url = "http://localhost:8000/phase2/monitor"
    
    payload = {
        "student_id": "DEMO-001",
        "metrics": {
            "attendance_pct": 62.5, 
            "cat1_score": 45.0,
            "cat2_score": 52.0
        }
    }

    print(f"[*] Injecting real-time semester metrics for Student: {payload['student_id']}")
    print(f"[*] Metrics: Attendance={payload['metrics']['attendance_pct']}%, CAT1={payload['metrics']['cat1_score']}\n")

    response = requests.post(url, json=payload)

    if response.status_code == 200:
        print("✅ SUCCESS: Phase 2 Completed\n")
        print(json.dumps(response.json(), indent=4))
    else:
        print(f"❌ ERROR {response.status_code}:")
        print(response.text)

if __name__ == "__main__":
    test_phase_2()