# test_phase1.py
import requests
import json
import cv2
import numpy as np
import os

def create_dummy_marksheet(filename="demo_marksheet.jpg"):
    """Generates a sample marksheet image with text for EasyOCR to read."""
    # Create a blank white image
    img = np.ones((400, 400, 3), dtype=np.uint8) * 255
    # Add dummy subject marks
    cv2.putText(img, "Math: 82", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(img, "Physics: 65", (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(img, "Computer: 91", (50, 260), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.imwrite(filename, img)
    return filename

def test_phase_1():
    print("==================================================")
    print("🚀 INITIATING PHASE 1: PRE-ENROLLMENT RISK ENGINE")
    print("==================================================")
    
    url = "http://localhost:8000/phase1/enroll"
    img_path = create_dummy_marksheet()
    
    demographics = {
        "state": "Delhi",
        "board": "CBSE",
        "school_type": "Private",
        "learning_style": "Visual"
    }
    data = {
        "student_id": "DEMO-001",
        "demographics_json": json.dumps(demographics)
    }

    print(f"[*] Generated synthetic marksheet: {img_path}")
    print(f"[*] Processing OCR and Random Forest Inference for Student: {data['student_id']}...\n")

    with open(img_path, "rb") as f:
        files = {"marksheet": (img_path, f, "image/jpeg")}
        response = requests.post(url, data=data, files=files)

    if response.status_code == 200:
        print("✅ SUCCESS: Phase 1 Completed\n")
        print(json.dumps(response.json(), indent=4))
    else:
        print(f"❌ ERROR {response.status_code}:")
        print(response.text)

    # Clean up the generated image
    if os.path.exists(img_path):
        os.remove(img_path)

if __name__ == "__main__":
    test_phase_1()