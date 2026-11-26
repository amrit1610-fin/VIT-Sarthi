# portal.py
import io
import json
import requests
import streamlit as st
from PIL import Image

from app.core.constants import STATE_SEDI_SCORES, BOARD_RIGOR_SCORES

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="VTOP AI - Student Early Warning System",
    page_icon="🎓",
    layout="wide"
)

# VTOP-inspired header styling
st.markdown("""
    <style>
    .portal-header {
        background-color: #1a3c6e;
        padding: 1.2rem 1.5rem;
        border-radius: 8px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .portal-header h1 { margin: 0; font-size: 1.8rem; color: white; }
    .portal-header p { margin: 4px 0 0 0; font-size: 0.95rem; color: #cbd5e1; }
    </style>
    <div class="portal-header">
        <h1>🎓 AI Student Early Warning & Career Guidance Portal</h1>
        <p>Integrated Academic Risk Prediction (PDF/OCR + ML + SHAP) & Dynamic Skill Roadmaps</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.title("Portal Navigation")
module = st.sidebar.radio(
    "Select Module",
    [
        "Phase 1: Day 1 Enrollment (OCR + ML)",
        "Phase 2: Mid-Sem Monitoring",
        "Phase 4: Career & Skill Roadmap"
    ]
)

st.sidebar.markdown("---")
try:
    health = requests.get(f"{API_URL}/", timeout=2)
    if health.status_code == 200:
        st.sidebar.success("🟢 Backend API: Online")
    else:
        st.sidebar.warning("🟡 Backend API: Issue Detected")
except Exception:
    st.sidebar.error("🔴 Backend API: Offline (Start Uvicorn)")

# ==========================================
# PHASE 1: DAY 1 ENROLLMENT
# ==========================================
if module == "Phase 1: Day 1 Enrollment (OCR + ML)":
    st.subheader("Phase 1: Pre-Enrollment Risk Assessment")
    st.write("Upload a 12th-grade marksheet (PDF or Image) to extract scores and predict Semester 1 risk.")

    col1, col2 = st.columns(2)
    with col1:
        student_id = st.text_input("Student Registration ID", "DEMO-001")
        state = st.selectbox("State / UT (SEDI 2025-26 Rated)", sorted(STATE_SEDI_SCORES.keys()), index=8)
        st.caption(f"📊 **SEDI 2025-26 Index:** `{STATE_SEDI_SCORES[state]:.3f}` *(National Avg: 0.568)*")
        board = st.selectbox("Education Board", list(BOARD_RIGOR_SCORES.keys()), index=2)
    with col2:
        school_type = st.selectbox("School Type", ["Private", "Public"])
        learning_style = st.selectbox("Learning Style", ["Visual", "Auditory", "Reading/Writing", "Kinesthetic"])
        uploaded_file = st.file_uploader("Upload 12th Marksheet (PDF/JPG/PNG)", type=["pdf", "jpg", "jpeg", "png"])

    sem1_subjects = st.multiselect(
        "Select Semester 1 Subjects (for Personalized Tackle Strategy)",
        [
            "Engineering Mathematics (Calculus & Linear Algebra)",
            "Engineering Physics",
            "Python / Programming Fundamentals",
            "Basic Electrical & Electronics Engineering",
            "Engineering Chemistry",
            "Technical English & Communication",
        ],
        default=[
            "Engineering Mathematics (Calculus & Linear Algebra)",
            "Engineering Physics",
            "Python / Programming Fundamentals",
        ]
    )
    st.session_state["student_id"] = student_id
    st.session_state["sem1_subjects"] = sem1_subjects

    if st.button("Analyze Marksheet & Predict Risk", type="primary"):
        if uploaded_file is None:
            st.warning("Please upload a marksheet file first.")
        else:
            demo_data = {
                "state": state,
                "board": board,
                "school_type": school_type,
                "learning_style": learning_style
            }

            # Send PDFs directly for instant PyMuPDF text extraction; resize images for EasyOCR
            if uploaded_file.type == "application/pdf":
                files = {"marksheet": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            else:
                img = Image.open(uploaded_file).convert("RGB")
                img.thumbnail((1600, 1600))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
                buf.seek(0)
                files = {"marksheet": ("marksheet.jpg", buf.getvalue(), "image/jpeg")}

            data = {"student_id": student_id, "demographics_json": json.dumps(demo_data)}

            with st.spinner("Extracting marks and running Random Forest + SHAP inference..."):
                try:
                    res = requests.post(f"{API_URL}/phase1/enroll", data=data, files=files)
                    if res.status_code == 200:
                        out = res.json()
                        st.success("Baseline Risk Assessment Complete!")

                        m1, m2, m3 = st.columns(3)
                        m1.metric("Student ID", out["student_id"])
                        m2.metric("Risk Probability", f"{out['risk_probability'] * 100:.1f}%")
                        m3.metric("Risk Category", out["risk_category"])

                        st.info(f"**Prescribed Action Plan:** {out['prescribed_plan']}")

                        st.markdown("### Explainable AI (SHAP Reasoning)")
                        for feature, details in out.get("shap_reasoning", {}).items():
                            st.write(f"- **{feature}**: {details.get('human_text')} *(Impact: {details.get('impact_score')})*")

                        if sem1_subjects:
                            st.markdown("---")
                            st.markdown(f"### 📚 Personalized Semester 1 Subject Strategy ({learning_style} Learner)")
                            is_at_risk = out["risk_category"] != "Safe"

                            strategy_bank = {
                                "Engineering Mathematics (Calculus & Linear Algebra)": {
                                    "Safe": "Focus on multi-variable calculus proofs and solve past VIT CAT papers 2 weeks before exams.",
                                    "Risk": "Bridge 12th-grade integration/differentiation gaps first; dedicate 45 mins daily to step-by-step problem sets.",
                                    "Visual": "Use 3Blue1Brown's *Essence of Calculus* & Desmos graphing to build geometric intuition."
                                },
                                "Engineering Physics": {
                                    "Safe": "Connect derivations directly to lab experiments and focus on numerical accuracy.",
                                    "Risk": "Review core 12th mechanics/optics formulas weekly and create a single-page formula sheet per module.",
                                    "Visual": "Use PhET Interactive Simulations to visualize wave optics and quantum mechanics concepts."
                                },
                                "Python / Programming Fundamentals": {
                                    "Safe": "Move beyond syntax—practice 3 LeetCode Easy problems weekly to build algorithmic speed.",
                                    "Risk": "Avoid passive reading; type and run every lab example manually and practice basic loops/functions daily.",
                                    "Visual": "Use Python Tutor (`pythontutor.com`) to visually trace how variables and loops execute in memory."
                                },
                                "Basic Electrical & Electronics Engineering": {
                                    "Safe": "Master KVL/KCL mesh analysis early so AC circuits and semiconductors feel straightforward.",
                                    "Risk": "Spend extra time on DC circuit fundamentals before mid-sems; practice 5 circuit-reduction problems per week.",
                                    "Visual": "Simulate circuits in Tinkercad or Falstad to see current flow in real time."
                                },
                                "Engineering Chemistry": {
                                    "Safe": "Summarize reaction mechanisms and industrial applications into concise revision tables.",
                                    "Risk": "Break memorization into 15-minute flashcard sessions (Anki) instead of cramming before CAT-1.",
                                    "Visual": "Draw color-coded mind maps linking polymers, electrochemistry, and water treatment steps."
                                },
                                "Technical English & Communication": {
                                    "Safe": "Focus on structured report writing and presentation delivery for project reviews.",
                                    "Risk": "Practice concise paragraph structuring and peer-review lab reports for grammar and clarity.",
                                    "Visual": "Use slide-deck storyboarding and annotated sample reports to model strong structure."
                                }
                            }

                            for subj in sem1_subjects:
                                tips = strategy_bank[subj]
                                base_tip = tips["Risk"] if is_at_risk else tips["Safe"]
                                with st.expander(f"📘 {subj}", expanded=True):
                                    st.write(f"**Core Action:** {base_tip}")
                                    if learning_style == "Visual":
                                        st.write(f"**Visual Tip:** {tips['Visual']}")
                                    elif learning_style == "Auditory":
                                        st.write("**Auditory Tip:** Record 2-minute voice summaries after each lecture and discuss concepts in study groups.")
                                    elif learning_style == "Kinesthetic":
                                        st.write("**Hands-On Tip:** Prioritize lab sessions, physical circuit/code builds, and timed mock problem-solving.")
                                    else:
                                        st.write("**Reading/Writing Tip:** Rewrite lecture slides into your own structured Cornell notes after every class.")
                    else:
                        st.error(f"API Error {res.status_code}: {res.text}")
                except Exception as e:
                    st.error(f"Connection failed: {e}")

# ==========================================
# PHASE 2: MID-SEMESTER MONITORING
# ==========================================
elif module == "Phase 2: Mid-Sem Monitoring":
    st.subheader("Phase 2: Dynamic Mid-Semester Risk Monitoring")
    st.write("Enter subject-wise Attendance, CAT-1, and CAT-2 marks to recalculate risk and get a targeted recovery plan.")

    default_subjects = [
        "Engineering Mathematics (Calculus & Linear Algebra)",
        "Engineering Physics",
        "Python / Programming Fundamentals",
    ]
    saved_subjects = st.session_state.get("sem1_subjects") or default_subjects
    saved_id = st.session_state.get("student_id", "DEMO-001")

    student_id = st.text_input("Student Registration ID", saved_id)

    st.markdown("#### 📝 Subject-Wise Mid-Semester Performance")
    subject_metrics = {}

    # Header row
    h1, h2, h3, h4 = st.columns([3, 2, 1.5, 1.5])
    h1.markdown("**Subject**")
    h2.markdown("**Attendance (%)**")
    h3.markdown("**CAT-1 (/50)**")
    h4.markdown("**CAT-2 (/50)**")

    for subj in saved_subjects:
        c1, c2, c3, c4 = st.columns([3, 2, 1.5, 1.5])
        c1.write(f"📘 {subj}")
        att = c2.slider("Att", 0.0, 100.0, 72.0, step=0.5, key=f"att_{subj}", label_visibility="collapsed")
        m1 = c3.number_input("CAT1", 0.0, 50.0, 24.0, step=0.5, key=f"cat1_{subj}", label_visibility="collapsed")
        m2 = c4.number_input("CAT2", 0.0, 50.0, 26.0, step=0.5, key=f"cat2_{subj}", label_visibility="collapsed")
        subject_metrics[subj] = {"attendance": att, "cat1": m1, "cat2": m2}

    if st.button("Recalculate Dynamic Risk & Generate Action Plan", type="primary"):
        # Compute aggregate metrics for the Phase 2 ML model
        n = len(subject_metrics)
        avg_att = sum(v["attendance"] for v in subject_metrics.values()) / n
        avg_cat1 = sum(v["cat1"] for v in subject_metrics.values()) / n
        avg_cat2 = sum(v["cat2"] for v in subject_metrics.values()) / n

        payload = {
            "student_id": student_id,
            "metrics": {
                "attendance_pct": round(avg_att, 2),
                "cat1_score": round(avg_cat1, 2),
                "cat2_score": round(avg_cat2, 2)
            }
        }

        with st.spinner("Fetching Phase 1 baseline from DB and recalculating risk..."):
            try:
                res = requests.post(f"{API_URL}/phase2/monitor", json=payload)
                if res.status_code == 200:
                    out = res.json()

                    if out.get("urgent_alert"):
                        st.error("🚨 URGENT ALERT TRIGGERED: Significant academic risk spike detected!")
                    else:
                        st.success("✅ Risk status updated.")

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Previous Category", out["previous_risk_category"])
                    m2.metric("Current Category", out["current_risk_category"])
                    m3.metric("Risk Shift", f"{out['risk_delta'] * 100:+.1f}%")

                    # --- Explainable AI (SHAP) ---
                    st.markdown("### 🔍 Why Did the Risk Change? (Explainable AI)")
                    reasoning = out.get("shap_reasoning", {})

                    if not reasoning:
                        st.info("No major risk drivers detected.")
                    else:
                        friendly_names = {
                            "attendance_pct": "Overall Attendance",
                            "cat1_score": "Average CAT-1 Performance",
                            "cat2_score": "Average CAT-2 Performance",
                            "math_score": "12th Mathematics",
                            "physics_score": "12th Physics",
                            "cs_score": "12th Computer Science",
                            "board_encoded": "Education Board",
                            "school_type_encoded": "School Type",
                            "state_sedi_score": "State SEDI Index",
                        }

                        sorted_factors = sorted(
                            reasoning.items(),
                            key=lambda item: abs(item[1].get("impact_score", 0)),
                            reverse=True
                        )

                        for feature, details in sorted_factors:
                            impact = details.get("impact_score", 0.0)
                            label = friendly_names.get(feature, feature.replace("_", " ").title())
                            impact_pct = f"{impact * 100:+.1f}%"

                            text = details.get("human_text", "")
                            text = text.replace("cat1_score:", "CAT-1:").replace("cat2_score:", "CAT-2:")
                            if feature in ("cat1_score", "cat2_score") and "/50" not in text:
                                text = text.replace(")", " / 50)")

                            if impact > 0:
                                st.error(f"🔺 **{label}** (`{impact_pct}` risk impact) — {text}")
                            else:
                                st.success(f"🔻 **{label}** (`{impact_pct}` risk impact) — {text}")

                    # --- Further Guidance & Subject-Wise Recovery Plan ---
                    st.markdown("---")
                    st.markdown("### 🎯 Further Guidance & Subject-Wise Recovery Plan")

                    current_cat = out["current_risk_category"]
                    if current_cat == "At-Risk":
                        st.warning(
                            "**Immediate Next Steps:** Schedule a 1-on-1 check-in with your faculty proctor this week, "
                            "prioritize attending all upcoming lectures to avoid debarment, and focus your FAT preparation on the red-flagged subjects below."
                        )
                    elif current_cat == "Monitor":
                        st.info(
                            "**Next Steps:** You are in the borderline zone. Stabilizing your attendance above 75% and "
                            "boosting your weaker subjects by 10–15% in the Final Assessment Test (FAT) will move you back to Safe."
                        )
                    else:
                        st.success(
                            "**Next Steps:** Your semester trajectory is strong. Maintain your attendance buffer and "
                            "start exploring Phase 4 career projects alongside your regular coursework."
                        )

                    recovery_topics = {
                        "Engineering Mathematics (Calculus & Linear Algebra)": {
                            "focus": "Eigenvalues/Eigenvectors, Multivariable Differentiation, and Multiple Integrals.",
                            "action": "Solve the last 3 years of FAT question papers and rework all CAT-1/CAT-2 mistakes step-by-step."
                        },
                        "Engineering Physics": {
                            "focus": "Quantum Mechanics (Schrödinger equations), Wave Optics, and Laser/Fiber Optics derivations.",
                            "action": "Build a 2-page formula & constants sheet and practice 5 numerical problems per module."
                        },
                        "Python / Programming Fundamentals": {
                            "focus": "Recursion, Dictionaries/Lists manipulation, File Handling, and dry-running nested loops.",
                            "action": "Re-code your lab assignments from scratch without looking at solutions; spend 30 mins/day on HackerRank/LeetCode Easy."
                        },
                        "Basic Electrical & Electronics Engineering": {
                            "focus": "KVL/KCL Mesh & Nodal Analysis, Thevenin/Norton theorems, and AC Phasor circuits.",
                            "action": "Practice drawing equivalent circuits cleanly and solve at least 10 circuit-reduction problems before FAT."
                        },
                        "Engineering Chemistry": {
                            "focus": "Electrochemistry (Nernst equation), Water Treatment numericals, and Polymer mechanisms.",
                            "action": "Use 15-minute daily flashcard reviews for reactions and memorize standard numerical templates."
                        },
                        "Technical English & Communication": {
                            "focus": "Formal report structure, comprehension precision, and technical grammar.",
                            "action": "Review faculty rubric feedback on your CAT essays and practice timed 20-minute writing drills."
                        }
                    }

                    for subj, vals in subject_metrics.items():
                        att = vals["attendance"]
                        avg_cat = (vals["cat1"] + vals["cat2"]) / 2
                        trend = vals["cat2"] - vals["cat1"]
                        guide = recovery_topics.get(subj, {
                            "focus": "Core lecture modules and past CAT questions.",
                            "action": "Review lecture notes weekly and clarify doubts during faculty office hours."
                        })

                        low_att = att < 75.0
                        low_marks = avg_cat < 25.0
                        borderline_marks = 25.0 <= avg_cat < 35.0

                        if low_att or low_marks:
                            status_badge = "🔴 High Priority"
                        elif borderline_marks:
                            status_badge = "🟡 Needs Polish"
                        else:
                            status_badge = "🟢 On Track"

                        with st.expander(f"{status_badge} — {subj} (Att: {att:.1f}% | Avg CAT: {avg_cat:.1f}/50)", expanded=(low_att or low_marks)):
                            if low_att:
                                st.error(f"**Attendance Alert ({att:.1f}%):** Below the 75% threshold. Do not miss any remaining classes in this subject to avoid exam debarment.")
                            if low_marks:
                                st.warning(f"**Marks Recovery (CAT-1: {vals['cat1']}/50 → CAT-2: {vals['cat2']}/50):** Prioritize this subject for FAT prep. **Key areas to cover:** {guide['focus']}")
                                st.write(f"**Recommended Action:** {guide['action']}")
                            elif borderline_marks:
                                st.info(f"**Score Boost Opportunity (Avg: {avg_cat:.1f}/50):** You have a passing base—tighten up **{guide['focus']}** to push into an A/S grade.")
                                st.write(f"**Recommended Action:** {guide['action']}")
                            else:
                                st.success(f"**Strong Standing (Avg: {avg_cat:.1f}/50):** Keep up your current study pace. Focus on quick revision of **{guide['focus']}** before FAT.")

                            if trend < -5:
                                st.caption(f"📉 *Note: Your score dipped by {abs(trend):.1f} marks between CAT-1 and CAT-2—revisit the newer modules covered in CAT-2.*")
                            elif trend > 5:
                                st.caption(f"📈 *Great momentum: You improved by +{trend:.1f} marks from CAT-1 to CAT-2!*")

                elif res.status_code == 404:
                    st.warning(f"404: {res.json().get('detail')} — Make sure this student has completed Phase 1 first.")
                else:
                    st.error(f"API Error {res.status_code}: {res.text}")
            except Exception as e:
                st.error(f"Connection failed: {e}")

# ==========================================
# PHASE 4: CAREER & SKILL ROADMAP
# ==========================================
elif module == "Phase 4: Career & Skill Roadmap":
    st.subheader("Phase 4: Adaptive Career & Skill Guidance")
    st.write("Generates a structured core roadmap from curated `.md` curricula augmented with live market trends.")

    col1, col2 = st.columns(2)
    with col1:
        student_id = st.text_input("Student Registration ID", "DEMO-001")
    with col2:
        career_interest = st.text_input("Career Interest (e.g., Data Science, Web Development)", "Data Science")

    if st.button("Generate Roadmap", type="primary"):
        payload = {"student_id": student_id, "career_interest": career_interest}
        with st.spinner("Loading core roadmap and checking live trends..."):
            try:
                res = requests.post(f"{API_URL}/phase4/guidance", json=payload)
                if res.status_code == 200:
                    out = res.json()
                    st.info(f"**Advisor Note:** {out['guidance_message']}")

                    if out.get("trending_skills"):
                        st.success(f"🔥 **Trending Market Skills:** {', '.join(out['trending_skills'])}")

                    st.markdown("---")
                    st.markdown(out["core_roadmap"])
                else:
                    st.error(f"API Error {res.status_code}: {res.text}")
            except Exception as e:
                st.error(f"Connection failed: {e}")