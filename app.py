import json
import pickle
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

GRADE_TO_MARK = {"AA": 10, "AB": 9, "BB": 8, "BC": 7, "CC": 6, "CD": 5, "DD": 4, "FP": 0}
GRADE_TO_LABEL = {10: "AA", 9: "AB", 8: "BB", 7: "BC", 6: "CC", 5: "CD", 4: "DD", 0: "FP"}

SEATING_MAP = {1: "Mostly Front Rows", 3: "Random", 5: "Mostly Back Rows"}
PARTICIPATION_MAP = {
    1: "Very Low Participation",
    2: "Low Participation",
    4: "High Participation",
    5: "Very High Participation",
}
PEER_MAP = {1: "Rare", 2: "Sometimes", 4: "Frequent", 5: "Regular"}
ATTENDANCE_MAP = {1: "Below 60%", 2: "60% - 74%", 3: "75% - 90%", 4: "91% - 100%"}
INTEREST_MAP = {1: "Very Low", 2: "Low", 4: "High", 5: "Very High"}
TEACHER_MAP = {
    1: "Unapproachable Nature & Poor Teaching Style",
    3: "Unapproachable Nature & Good Teaching Style",
    4: "Approachable Nature & Poor Teaching Style",
    6: "Approachable Nature & Good Teaching Style",
}

DEFAULT_SUBJECT_META = {"credits": 3, "abs_diff": 2}

SUBJECTS_DATA = {
    "Engineering Drawing and Sketching": {"credits": 1, "abs_diff": 3},
    "Basic Economics": {"credits": 2, "abs_diff": 1},
    "English Communication Skills": {"credits": 2, "abs_diff": 1},
    "Introduction to Mechanical Systems": {"credits": 2, "abs_diff": 2},
    "Modern Physics": {"credits": 3, "abs_diff": 3},
    "Mathematics II": {"credits": 4, "abs_diff": 4},
    "Classical Physics": {"credits": 3, "abs_diff": 2},
    "Environmental Science": {"credits": 2, "abs_diff": 1},
    "Programming with Python": {"credits": 2, "abs_diff": 2},
    "Engineering Chemistry": {"credits": 3, "abs_diff": 2},
    "Basics of Electronics Engineering": {"credits": 2, "abs_diff": 2},
    "Basics of Electrical Engineering": {"credits": 2, "abs_diff": 3},
    "Mathematics I": {"credits": 4, "abs_diff": 3},
    "Applied Probability and Statistics": {"credits": 3, "abs_diff": 2},
    "Casting Welding and Forming": {"credits": 3, "abs_diff": 2},
    "Engineering Mechanics": {"credits": 3, "abs_diff": 2},
    "Engineering Thermodynamics": {"credits": 4, "abs_diff": 4},
    "Kinematics of Machines": {"credits": 3, "abs_diff": 2},
    "Basics of Management": {"credits": 3, "abs_diff": 1},
    "Fluid Mechanics": {"credits": 4, "abs_diff": 3},
    "Materials Science and Engineering": {"credits": 3, "abs_diff": 2},
    "Mechanical Measurements and Metrology": {"credits": 3, "abs_diff": 2},
    "Solid Mechanics": {"credits": 4, "abs_diff": 3},
    "Operations Planning and Control": {"credits": 3, "abs_diff": 2},
    "Applied machine learning": {"credits": 3, "abs_diff": 3},
    "Mechatronics in Manufacturing": {"credits": 3, "abs_diff": 3},
    "Dynamics of Machines": {"credits": 4, "abs_diff": 4},
    "Heat Transfer": {"credits": 4, "abs_diff": 4},
    "I C Engines": {"credits": 3, "abs_diff": 2},
    "Science of Machining": {"credits": 4, "abs_diff": 3},
    "Introduction to Standardization": {"credits": 1, "abs_diff": 1},
    "Industrial Engineering": {"credits": 2, "abs_diff": 2},
    "Operations Research": {"credits": 3, "abs_diff": 4},
    "Control System Engineering": {"credits": 4, "abs_diff": 4},
    "CAD & CAM": {"credits": 3, "abs_diff": 2},
    "Design of Machine Elements": {"credits": 4, "abs_diff": 3},
    "Fluid and Turbo Machines": {"credits": 4, "abs_diff": 3},
    "Refrigeration and Air Conditioning": {"credits": 3, "abs_diff": 3},
    "Product Design and Development": {"credits": 3, "abs_diff": 2},
    "Supply Chain Management": {"credits": 3, "abs_diff": 2},
    "Advanced Machining & Additive Manufacturing": {"credits": 3, "abs_diff": 3},
    "Design of Mechanical Systems": {"credits": 4, "abs_diff": 4},
    "Automobile Engineering": {"credits": 3, "abs_diff": 2},
    "Industry 4.0": {"credits": 3, "abs_diff": 2},
    "Mechanics of Composites": {"credits": 3, "abs_diff": 4},
    "Metal Forming": {"credits": 3, "abs_diff": 3},
    "Project Management": {"credits": 3, "abs_diff": 1},
    "Air Conditioning System Design": {"credits": 3, "abs_diff": 3},
    "Artificial Intelligence for Robotic systems": {"credits": 3, "abs_diff": 4},
    "Lean Six Sigma": {"credits": 3, "abs_diff": 2},
    "Tool Engineering": {"credits": 3, "abs_diff": 3},
    "Welding Engineering & Technology": {"credits": 3, "abs_diff": 2},
    "Introduction to Engineering Materials": {"credits": 3, "abs_diff": 1},
    "Fuels, Furnaces and Refractories": {"credits": 4, "abs_diff": 2},
    "Introduction to Physical Metallurgy": {"credits": 4, "abs_diff": 3},
    "Mineral Processing": {"credits": 3, "abs_diff": 2},
    "Electrometallurgy & Corrosion": {"credits": 4, "abs_diff": 3},
    "Foundry Technology": {"credits": 4, "abs_diff": 2},
    "Introduction to Extractive Metallurgy": {"credits": 4, "abs_diff": 3},
    "Mechanical Behaviour and Testing of Metals": {"credits": 4, "abs_diff": 3},
    "Metallurgical Thermodynamics and Kinetics": {"credits": 4, "abs_diff": 4},
    "Computer Aided Design and Computer Aided Manufacturing (Program Linked EAS)": {"credits": 2, "abs_diff": 2},
    "Basics of Transport Phenomena": {"credits": 4, "abs_diff": 4},
    "Iron Making": {"credits": 4, "abs_diff": 3},
    "Mechanical Working of Metals": {"credits": 4, "abs_diff": 3},
    "NDT and Evaluation": {"credits": 3, "abs_diff": 2},
    "Phase Transformations": {"credits": 4, "abs_diff": 4},
    "Introduction to Nanomaterials and Technology": {"credits": 3, "abs_diff": 3},
    "Materials Characterization": {"credits": 3, "abs_diff": 3},
    "Powder Metallurgy": {"credits": 3, "abs_diff": 2},
    "Principles of Heat Treatment": {"credits": 4, "abs_diff": 3},
    "Production of Sponge Iron and Ferroalloys": {"credits": 3, "abs_diff": 2},
    "Design and selection of materials": {"credits": 3, "abs_diff": 3},
    "High Temperature Corrosion": {"credits": 3, "abs_diff": 3},
    "Composite Materials": {"credits": 4, "abs_diff": 3},
    "Joining of Materials": {"credits": 4, "abs_diff": 2},
    "Non-Ferrous Extractive Metallurgy": {"credits": 4, "abs_diff": 3},
    "Steel Making": {"credits": 4, "abs_diff": 3},
    "Light Metals and Alloys": {"credits": 3, "abs_diff": 2},
    "Welding Metallurgy": {"credits": 3, "abs_diff": 3},
    "Fracture & Failure": {"credits": 3, "abs_diff": 4},
    "Physical Metallurgy of Alloy Steels": {"credits": 3, "abs_diff": 4},
    "Surface Engineering": {"credits": 3, "abs_diff": 2},
    "Automotive and Aerospace Material": {"credits": 3, "abs_diff": 2},
    "Metallurgy of Additive Manufacturing": {"credits": 3, "abs_diff": 3},
    "Secondary Steel Making": {"credits": 3, "abs_diff": 3},
    "Electronic and Magnetic Materials": {"credits": 3, "abs_diff": 4},
    "Power Generation Sources": {"credits": 4, "abs_diff": 1},
    "Network Theory": {"credits": 4, "abs_diff": 3},
    "Measurements and Actuators": {"credits": 4, "abs_diff": 2},
    "Advanced Programming for Design": {"credits": 3, "abs_diff": 2},
    "Analysis & Design of Digital Logic Circuits": {"credits": 4, "abs_diff": 2},
    "Electrical Machines-I": {"credits": 4, "abs_diff": 3},
    "Integrated Electronics": {"credits": 4, "abs_diff": 3},
    "Network, Systems and Signals": {"credits": 4, "abs_diff": 4},
    "Advanced Engineering Mathematics": {"credits": 4, "abs_diff": 4},
    "Control Systems Engineering": {"credits": 3, "abs_diff": 3},
    "Electrical Machines-II": {"credits": 4, "abs_diff": 4},
    "Microprocessor and Microcontroller": {"credits": 4, "abs_diff": 3},
    "Power Electronics-I": {"credits": 4, "abs_diff": 3},
    "Transmission and Distribution Systems": {"credits": 4, "abs_diff": 2},
    "Principles of Communication Engineering": {"credits": 4, "abs_diff": 3},
    "Modern Control Engineering": {"credits": 4, "abs_diff": 4},
    "Power Electronics-II": {"credits": 4, "abs_diff": 4},
    "Power System Switchgear and Protection": {"credits": 4, "abs_diff": 3},
    "Advanced Power Transmission": {"credits": 4, "abs_diff": 3},
    "Digital Signal Processing and Applications": {"credits": 4, "abs_diff": 4},
    "Electric Drives and Control": {"credits": 4, "abs_diff": 4},
    "Industrial Machine Learning": {"credits": 4, "abs_diff": 3},
    "Operation and Control of Power Systems": {"credits": 4, "abs_diff": 4},
    "Computer Aided Power System Analysis": {"credits": 4, "abs_diff": 3},
    "Computer Architecture and Organization": {"credits": 4, "abs_diff": 3},
    "Optimal Control Systems": {"credits": 4, "abs_diff": 4},
    "Power System Restructuring, Deregulation and Economics": {"credits": 4, "abs_diff": 2},
    "Electronic Measurement & Instrumentation": {"credits": 3, "abs_diff": 2},
    "Electronics Devices and Circuits": {"credits": 3, "abs_diff": 3},
    "Signals and Systems": {"credits": 3, "abs_diff": 4},
    "Analog Communication (M1)": {"credits": 3, "abs_diff": 3},
    "Data Structures and Algorithms": {"credits": 3, "abs_diff": 3},
    "Digital Logic Design (M2)": {"credits": 3, "abs_diff": 2},
    "Electro-Magnetic Field Theory": {"credits": 3, "abs_diff": 4},
    "Linear Integrated Circuits": {"credits": 3, "abs_diff": 3},
    "Operating System Concepts": {"credits": 3, "abs_diff": 2},
    "Technical Documentation": {"credits": 1, "abs_diff": 1},
    "Analog CMOS IC": {"credits": 3, "abs_diff": 4},
    "Computer Architecture": {"credits": 3, "abs_diff": 3},
    "Digital Communication Systems": {"credits": 3, "abs_diff": 3},
    "Digital Signal Processing": {"credits": 3, "abs_diff": 4},
    "Microwave Engineering": {"credits": 3, "abs_diff": 3},
    "VLSI Testing & Testability": {"credits": 3, "abs_diff": 3},
    "Antenna & Wave Propagation": {"credits": 3, "abs_diff": 3},
    "Digital CMOS IC": {"credits": 3, "abs_diff": 3},
    "Embedded Systems": {"credits": 3, "abs_diff": 3},
    "Microprocessors": {"credits": 3, "abs_diff": 3},
    "Management Principles for Engineers": {"credits": 3, "abs_diff": 1},
    "Computer & Network Security": {"credits": 3, "abs_diff": 2},
    "Optical Communication Systems": {"credits": 3, "abs_diff": 3},
    "Satellite & Radar Engineering": {"credits": 3, "abs_diff": 3},
    "Wireless and 5G Communication": {"credits": 3, "abs_diff": 3},
    "Neural Networks & Fuzzy Logic": {"credits": 3, "abs_diff": 3},
    "Advanced Digital Communication Systems": {"credits": 3, "abs_diff": 4},
    "Advanced Semiconductor Devices": {"credits": 3, "abs_diff": 4},
    "Advanced Optical Communication Systems": {"credits": 3, "abs_diff": 4},
    "VLSI signal processing architectures": {"credits": 3, "abs_diff": 4},
    "CAD Algorithms for Synthesis of VLSI System": {"credits": 3, "abs_diff": 4},
    "Artificial Intelligence and Expert Systems": {"credits": 3, "abs_diff": 3},
    "Surveying": {"credits": 3, "abs_diff": 2},
    "Engineering Geology": {"credits": 3, "abs_diff": 2},
    "Mechanics of Solids": {"credits": 4, "abs_diff": 3},
    "Advanced Surveying": {"credits": 2, "abs_diff": 3},
    "Building Technology": {"credits": 2, "abs_diff": 2},
    "Introduction to Satellite Based Positioning": {"credits": 2, "abs_diff": 2},
    "Construction Materials": {"credits": 3, "abs_diff": 1},
    "Structural Analysis": {"credits": 4, "abs_diff": 4},
    "Numerical Methods & Optimization": {"credits": 3, "abs_diff": 3},
    "Building Planning & Services": {"credits": 2, "abs_diff": 2},
    "Design of RCC Structures": {"credits": 3, "abs_diff": 3},
    "Environmental Engineering - I": {"credits": 3, "abs_diff": 2},
    "Geotechnical Engineering - I": {"credits": 4, "abs_diff": 3},
    "Hydraulic Engineering": {"credits": 4, "abs_diff": 3},
    "Transportation Engineering - I": {"credits": 3, "abs_diff": 2},
    "Design of RCC Systems": {"credits": 4, "abs_diff": 4},
    "Design of Steel Structures": {"credits": 4, "abs_diff": 4},
    "Environmental Engineering-II": {"credits": 3, "abs_diff": 3},
    "Geotechnical Engineering-II": {"credits": 4, "abs_diff": 4},
    "Hydrology": {"credits": 4, "abs_diff": 2},
    "Transportation Engineering - II": {"credits": 3, "abs_diff": 3},
    "Soft Skills and Personality Development": {"credits": 2, "abs_diff": 1},
    "Construction Project Management": {"credits": 3, "abs_diff": 2},
    "Estimation and Costing": {"credits": 4, "abs_diff": 2},
    "Water Resources Engineering": {"credits": 3, "abs_diff": 3},
    "Numerical Methods": {"credits": 3, "abs_diff": 3},
    "Design of Hydraulic Structures": {"credits": 3, "abs_diff": 4},
    "Dynamics of Structures": {"credits": 3, "abs_diff": 4},
    "Earth Dams": {"credits": 3, "abs_diff": 3},
    "Finite Element Method": {"credits": 3, "abs_diff": 4},
    "Landfill Engineering": {"credits": 3, "abs_diff": 2},
    "Prestressed Concrete": {"credits": 3, "abs_diff": 4},
    "Soil Dynamics": {"credits": 3, "abs_diff": 4},
    "Solid Waste Management": {"credits": 3, "abs_diff": 2},
    "Problem Solving using C": {"credits": 2, "abs_diff": 2},
    "Discrete Mathematics": {"credits": 3, "abs_diff": 3},
    "Technical Writing": {"credits": 1, "abs_diff": 1},
    "Data Communications": {"credits": 3, "abs_diff": 2},
    "Design and Analysis of Algorithms": {"credits": 3, "abs_diff": 4},
    "Digital Circuits and Microprocessors": {"credits": 3, "abs_diff": 3},
    "MATHEMATICS FOR AI": {"credits": 3, "abs_diff": 4},
    "Object Oriented Analysis and Design": {"credits": 3, "abs_diff": 2},
    "SOCIAL SCIENCES AND PROFESIONAL ETHICS": {"credits": 4, "abs_diff": 1},
    "BASICS OF MANAGEMENT": {"credits": 3, "abs_diff": 1},
    "Computer Networks": {"credits": 3, "abs_diff": 3},
    "Computer Organization and Architecture": {"credits": 4, "abs_diff": 3},
    "Database Information Systems": {"credits": 3, "abs_diff": 2},
    "Machine Learning": {"credits": 3, "abs_diff": 3},
    "Theory of Computation": {"credits": 4, "abs_diff": 4},
    "Compiler Design": {"credits": 3, "abs_diff": 4},
    "Cryptography": {"credits": 3, "abs_diff": 4},
    "Emerging Technologies for CS": {"credits": 3, "abs_diff": 2},
    "Operating System": {"credits": 3, "abs_diff": 3},
    "Software Engineering (Minor)": {"credits": 3, "abs_diff": 2},
    "Blockchain Technologies": {"credits": 3, "abs_diff": 3},
    "Deep Learning": {"credits": 3, "abs_diff": 4},
    "Operating System (Minor)": {"credits": 3, "abs_diff": 3},
    "Data Structures (Minor)": {"credits": 3, "abs_diff": 3},
    "Artificial Intelligence (AI)": {"credits": 3, "abs_diff": 3},
    "Computer and Network Security (CNS)": {"credits": 3, "abs_diff": 3},
    "Digital Image Processing (DIP)": {"credits": 3, "abs_diff": 3},
    "Parallel and Distributed Computing (PDC)": {"credits": 3, "abs_diff": 4},
    "Malware Analysis": {"credits": 3, "abs_diff": 4},
    "Wireless Networks (WN)": {"credits": 3, "abs_diff": 2},
    "Data Structures": {"credits": 4, "abs_diff": 3},
    "Computer Vision": {"credits": 3, "abs_diff": 4},
    "Decentralized Learning": {"credits": 3, "abs_diff": 4},
    "Full Stack Development": {"credits": 3, "abs_diff": 2},
    "Information Retrieval": {"credits": 3, "abs_diff": 3},
    "Natural Language Processing": {"credits": 3, "abs_diff": 4},
    "Topics in Operating System": {"credits": 3, "abs_diff": 4},
    "Introduction to Chemical Engineering": {"credits": 3, "abs_diff": 1},
    "Chemical Engineering Thermodynamics-I": {"credits": 4, "abs_diff": 3},
    "Chemical Process Calculations": {"credits": 4, "abs_diff": 3},
    "Process Instrumentation": {"credits": 3, "abs_diff": 2},
    "Computer Aided Numerical Methods": {"credits": 4, "abs_diff": 2},
    "Chemical Engineering Thermodynamics-II": {"credits": 4, "abs_diff": 4},
    "Conventional & Alternate Energy Resources": {"credits": 3, "abs_diff": 2},
    "Mechanical Operations": {"credits": 4, "abs_diff": 2},
    "Fundamentals of Materials Science and Engineering": {"credits": 3, "abs_diff": 2},
    "Heat Transfer Operations": {"credits": 4, "abs_diff": 3},
    "Industrial Pollution Abatement": {"credits": 4, "abs_diff": 2},
    "Mass Transfer-I": {"credits": 4, "abs_diff": 3},
    "AI and ML in Chemical Engineering": {"credits": 4, "abs_diff": 3},
    "Chemical Reaction Engineering-II": {"credits": 4, "abs_diff": 4},
    "Mass Transfer-II": {"credits": 4, "abs_diff": 4},
    "Process Dynamics and Control": {"credits": 4, "abs_diff": 4},
    "Process Safety and Hazards": {"credits": 4, "abs_diff": 2},
    "DL": {"credits": 3, "abs_diff": 4},
    "Big Data": {"credits": 3, "abs_diff": 3},
    "IoT": {"credits": 3, "abs_diff": 2},
    "Advanced Process Control": {"credits": 4, "abs_diff": 4},
    "CFD in Chemical Engineering": {"credits": 4, "abs_diff": 4},
    "Mechanical Design of Process Equipment": {"credits": 4, "abs_diff": 3},
    "Nano-materials & Characterization": {"credits": 3, "abs_diff": 3},
    "Optimization of Chemical Processes": {"credits": 3, "abs_diff": 4},
    "Polymer Science and Technology": {"credits": 3, "abs_diff": 2},
    "Process Integration": {"credits": 3, "abs_diff": 3},
    "Solid & Hazard Waste Management": {"credits": 3, "abs_diff": 2},
    "Petroleum, Petrochemicals & Natural Gas Engineering": {"credits": 3, "abs_diff": 2},
    "Non-Conventional Energy Sources": {"credits": 3, "abs_diff": 2},
    "PROBLEM SOLVING WITH C": {"credits": 2, "abs_diff": 2},
    "Discrete Structure": {"credits": 3, "abs_diff": 3},
    "Social Sciences and Professional Ethics": {"credits": 4, "abs_diff": 1},
    "Algorithm Design": {"credits": 3, "abs_diff": 4},
    "Automata Theory": {"credits": 4, "abs_diff": 4},
    "Digital Systems and Computer Architecture": {"credits": 4, "abs_diff": 3},
    "Foundations of Data Science": {"credits": 3, "abs_diff": 2},
    "Artificial Neural Network": {"credits": 3, "abs_diff": 3},
    "Data Communication and Networks": {"credits": 3, "abs_diff": 2},
    "Database Management System": {"credits": 3, "abs_diff": 2},
    "Introduction to Artificial Intelligence": {"credits": 3, "abs_diff": 2},
    "Introduction to Compiler Design": {"credits": 3, "abs_diff": 4},
    "Big Data Analytics": {"credits": 3, "abs_diff": 3},
    "Data Mining and Warehousing": {"credits": 3, "abs_diff": 2},
    "Image Processing": {"credits": 3, "abs_diff": 3},
    "Principles of Machine Learning": {"credits": 3, "abs_diff": 3},
    "High Performance Computing": {"credits": 3, "abs_diff": 4},
    "Information Security": {"credits": 3, "abs_diff": 3},
    "Internship": {"credits": 20, "abs_diff": 2},
    "Project": {"credits": 6, "abs_diff": 2},
    "Elective": {"credits": 3, "abs_diff": 2},
}


def load_artifacts():
    with (MODELS_DIR / "rf_model.pkl").open("rb") as handle:
        rf_model = pickle.load(handle)
    with (MODELS_DIR / "et_model.pkl").open("rb") as handle:
        et_model = pickle.load(handle)
    with (MODELS_DIR / "dt_model.pkl").open("rb") as handle:
        dt_model = pickle.load(handle)
    with (MODELS_DIR / "gb_model.pkl").open("rb") as handle:
        gb_model = pickle.load(handle)
    with (MODELS_DIR / "ohe.pkl").open("rb") as handle:
        ohe = pickle.load(handle)
    with (MODELS_DIR / "imputer.pkl").open("rb") as handle:
        imputer = pickle.load(handle)
    with (MODELS_DIR / "model_stats.json").open("r", encoding="utf-8") as handle:
        model_stats = json.load(handle)
    return {"rf": rf_model, "et": et_model, "dt": dt_model, "gb": gb_model}, ohe, imputer, model_stats


MODEL_DATA = load_artifacts()
MODELS = MODEL_DATA[0]
OHE = MODEL_DATA[1]
IMPUTER = MODEL_DATA[2]
MODEL_STATS = MODEL_DATA[3]


def decode_categorical(value, mapping, fallback):
    if value is None:
        return fallback
    return mapping.get(int(value), fallback)


def compute_trend_sgpa(previous_sgpas, fallback_mean):
    previous_sgpas = [float(v) for v in (previous_sgpas or [])]
    if not previous_sgpas:
        return float(fallback_mean)
    if len(previous_sgpas) == 1:
        return float(np.clip(previous_sgpas[-1], 0.0, 10.0))
    x = np.arange(1, len(previous_sgpas[:-1]) + 1, dtype=float)
    y = np.array(previous_sgpas[:-1], dtype=float)
    if len(x) == 0:
        return float(np.clip(previous_sgpas[-1], 0.0, 10.0))
    x_mean = x.mean()
    y_mean = y.mean()
    denom = np.sum((x - x_mean) ** 2)
    slope = 0.0 if denom == 0 else float(np.sum((x - x_mean) * (y - y_mean)) / denom)
    predicted = previous_sgpas[-1] + slope
    return float(np.clip(predicted, 0.0, 10.0))


def label_from_grade_encoded(value):
    lookup = {0: "FP", 4: "DD", 5: "CD", 6: "CC", 7: "BC", 8: "BB", 9: "AB", 10: "AA"}
    return lookup.get(int(value), "FP")


def predict_grade_for_subject(feature_row, behavioral_profile, subject_name, ensemble_weights, model_stats):
    numeric_features = np.array([feature_row], dtype=float)
    cat_values = [
        behavioral_profile["seating"],
        behavioral_profile["participation"],
        behavioral_profile["peer_behaviour"],
        behavioral_profile["attendance"],
        behavioral_profile["interest"],
        behavioral_profile["teacher"],
    ]
    cat_features = np.array([cat_values], dtype=object)
    encoded = OHE.transform(cat_features)
    combined = np.hstack([numeric_features, encoded])
    combined = IMPUTER.transform(combined)

    sum_probs = np.zeros(len(model_stats["grade_classes"]))
    for model_name, model in MODELS.items():
        proba = model.predict_proba(combined)[0]
        weight = ensemble_weights.get(model_name, 0.0)
        sum_probs += proba * weight

    class_index = int(np.argmax(sum_probs))
    encoded_grade = model_stats["grade_classes"][class_index]
    grade_label = label_from_grade_encoded(encoded_grade)
    return grade_label, encoded_grade, sum_probs


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True, silent=True) or {}
    behavioral = payload.get("behavioral") or {}
    previous_sgpas = payload.get("previous_sgpas") or []
    input_subjects = payload.get("subjects") or []

    fallback_mean = float(MODEL_STATS.get("predicted_sgpa_mean", 7.0))
    predicted_sgpa = compute_trend_sgpa(previous_sgpas, fallback_mean)

    subject_results = []
    for item in input_subjects:
        subject_name = item.get("name")
        if not subject_name:
            continue
        subject_meta = SUBJECTS_DATA.get(subject_name, DEFAULT_SUBJECT_META)
        credits = int(subject_meta.get("credits", 3))
        abs_diff = float(subject_meta.get("abs_diff", 2))

        if item.get("is_sem8"):
            manual_grade = str(item.get("grade_manual") or "BB").upper()
            grade_label = manual_grade if manual_grade in GRADE_TO_MARK else "BB"
            source = "manual"
            grade_mark = GRADE_TO_MARK.get(grade_label, 8)
            subject_results.append({
                "name": subject_name,
                "grade": grade_label,
                "grade_mark": float(grade_mark),
                "credits": credits,
                "source": source,
            })
            continue

        filled = bool(item.get("filled", False))
        attendance = int(item.get("attendance", 3)) if filled else 3
        interest = int(item.get("interest", 4)) if filled else 4
        teacher = int(item.get("teacher", 3)) if filled else 3
        rel_align = float(item.get("rel_align", 0.0) or 0.0)
        rel_ec = float(item.get("rel_ec", 0.0) or 0.0)

        if not filled:
            attendance = 3
            interest = 4
            teacher = 3
            rel_align = 0.0
            rel_ec = 0.0

        seating = int(behavioral.get("seating", 3))
        participation = int(behavioral.get("participation", 2))
        peer_behaviour = int(behavioral.get("peer_behaviour", 2))
        jee = float(behavioral.get("jee_percentile", 75.0))
        screen_time = int(behavioral.get("screen_time", 3))
        study_hours = int(behavioral.get("study_hours", 2))
        exam_study_hours = int(behavioral.get("exam_study_hours", 4))

        attendance_label = decode_categorical(attendance, ATTENDANCE_MAP, "75% - 90%")
        interest_label = decode_categorical(interest, INTEREST_MAP, "High")
        teacher_label = decode_categorical(teacher, TEACHER_MAP, "Unapproachable Nature & Good Teaching Style")
        seating_label = decode_categorical(seating, SEATING_MAP, "Random")
        participation_label = decode_categorical(participation, PARTICIPATION_MAP, "Low Participation")
        peer_label = decode_categorical(peer_behaviour, PEER_MAP, "Sometimes")

        relative_diff = predicted_sgpa - abs_diff

        feature_row = [
            jee,
            float(screen_time),
            float(study_hours),
            float(exam_study_hours),
            float(relative_diff),
            float(rel_align),
            float(rel_ec),
            float(predicted_sgpa),
        ]

        behavioral_profile = {
            "seating": seating_label,
            "participation": participation_label,
            "peer_behaviour": peer_label,
            "attendance": attendance_label,
            "interest": interest_label,
            "teacher": teacher_label,
        }

        grade_label, _, _ = predict_grade_for_subject(
            feature_row,
            behavioral_profile,
            subject_name,
            MODEL_STATS.get("ensemble_weights", {}),
            MODEL_STATS,
        )
        grade_mark = GRADE_TO_MARK.get(grade_label, 8)
        source = "default" if not filled else "model"

        subject_results.append({
            "name": subject_name,
            "grade": grade_label,
            "grade_mark": float(grade_mark),
            "credits": credits,
            "source": source,
        })

    semester_sgpa = 0.0
    credit_total = 0
    for result in subject_results:
        semester_sgpa += float(result["grade_mark"]) * int(result["credits"])
        credit_total += int(result["credits"])

    if credit_total > 0:
        current_sgpa = float(semester_sgpa / credit_total)
    else:
        current_sgpa = float(predicted_sgpa)

    all_sgpas = [float(v) for v in previous_sgpas]
    all_sgpas.append(current_sgpa)
    cgpa = float(np.mean(all_sgpas)) if all_sgpas else current_sgpa

    return jsonify({
        "success": True,
        "subjects": subject_results,
        "current_sgpa": round(current_sgpa, 2),
        "all_sgpas": [round(v, 2) for v in all_sgpas],
        "cgpa": round(cgpa, 2),
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
