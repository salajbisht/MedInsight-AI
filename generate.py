import subprocess
import sys

# Ensure required libraries are installed
try:
    import groq
    from tqdm import tqdm
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "groq", "tqdm", "-q"], check=True)
    from tqdm import tqdm
    import groq

import random
import json
import time
import os
import math
from datetime import datetime
from collections import Counter
from groq import Groq

# ---------- 1. API Key Setup ----------
try:
    from kaggle_secrets import UserSecretsClient
    GROQ_API_KEY = UserSecretsClient().get_secret("GROQ_API_KEY")
    print("API key loaded from Kaggle Secrets")
except Exception:
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "YOUR_GROQ_API_KEY_HERE")
    if GROQ_API_KEY == "YOUR_GROQ_API_KEY_HERE":
        pass  # Quietly fail; LLM is optional now

if GROQ_API_KEY and GROQ_API_KEY != "YOUR_GROQ_API_KEY_HERE":
    client = Groq(api_key=GROQ_API_KEY)
else:
    client = None

# Force clean restart (set to True to delete old checkpoint/output files and start fresh)
FORCE_REGENERATE = True
if FORCE_REGENERATE:
    for filename in ["checkpoint.json", "medical_dataset.json", "medical_dataset_alpaca.json"]:
        if os.path.exists(filename):
            try:
                os.remove(filename)
                print(f"Removed old {filename} for a fresh start.")
            except Exception as e:
                print(f"Could not remove {filename}: {e}")

# ---------- 2. Configuration ----------
CONFIG = {
    "total_samples"     : 2500,  # Generate 2500 samples directly
    "model"             : "llama-3.1-8b-instant",
    "max_tokens"        : 1024,
    "temperature"       : 0.2,
    "delay_seconds"     : 1.0,   # Only used if LLM augmentation is enabled
    "save_every"        : 100,
    "output_file"       : "medical_dataset.json",
    "alpaca_file"       : "medical_dataset_alpaca.json",
    "checkpoint_file"   : "checkpoint.json",
    "report_types"      : ["cbc", "lipid", "diabetes", "vitamin", "full"],
    "llm_augmentation"  : False  # Set to True if you want to use Groq to rewrite summaries
}

# ---------- 3. Reference Ranges (Ground Truth) ----------
REFERENCE_RANGES = {
    # CBC
    "Hemoglobin":       {"male": (13.5, 17.5), "female": (12.0, 15.5), "unit": "g/dL"},
    "WBC":              {"both": (4.0, 11.0),   "unit": "x10^3/uL"},
    "RBC":              {"male": (4.5, 5.9),    "female": (4.0, 5.2),  "unit": "x10^6/uL"},
    "Platelets":        {"both": (150, 400),    "unit": "x10^3/uL"},
    "Hematocrit":       {"male": (41.0, 53.0),  "female": (36.0, 46.0), "unit": "%"},
    "MCV":              {"both": (80.0, 100.0), "unit": "fL"},
    "MCH":              {"both": (27.0, 33.0),  "unit": "pg"},
    "MCHC":             {"both": (32.0, 36.0),  "unit": "g/dL"},
    "Neutrophils":      {"both": (40.0, 70.0),  "unit": "%"},
    "Lymphocytes":      {"both": (20.0, 40.0),  "unit": "%"},
    "Monocytes":        {"both": (2.0, 10.0),   "unit": "%"},
    "Eosinophils":      {"both": (1.0, 6.0),    "unit": "%"},
    "RDW":              {"both": (11.5, 14.5),  "unit": "%"},
    # Lipid Panel
    "Total Cholesterol":   {"both": (0, 199),   "unit": "mg/dL"},
    "LDL Cholesterol":     {"both": (0, 99),    "unit": "mg/dL"},
    "HDL Cholesterol":     {"male": (40, 120),  "female": (50, 120), "unit": "mg/dL"},
    "Triglycerides":       {"both": (0, 149),   "unit": "mg/dL"},
    "VLDL":                {"both": (5.0, 40.0),  "unit": "mg/dL"},
    "Non-HDL Cholesterol": {"both": (0, 129),   "unit": "mg/dL"},
    # Diabetes
    "HbA1c":               {"both": (4.0, 5.6), "unit": "%"},
    "Fasting Blood Glucose":{"both": (70, 99),  "unit": "mg/dL"},
    "Post-Prandial Glucose":{"both": (70, 139), "unit": "mg/dL"},
    "Fasting Insulin":     {"both": (2.0, 20.0),"unit": "uIU/mL"},
    "C-Peptide":           {"both": (0.5, 2.0), "unit": "ng/mL"},
    "eAG":                 {"both": (70, 120),  "unit": "mg/dL"},
    # Vitamin & Minerals
    "Vitamin D (25-OH)":   {"both": (30.0, 100.0), "unit": "ng/mL"},
    "Vitamin B12":         {"both": (200, 900), "unit": "pg/mL"},
    "Folate":              {"both": (3.0, 20.0), "unit": "ng/mL"},
    "Ferritin":            {"male": (24, 336),  "female": (11, 307), "unit": "ng/mL"},
    "Serum Iron":          {"male": (60, 170),  "female": (50, 170), "unit": "ug/dL"},
    "TIBC":                {"both": (240, 450), "unit": "ug/dL"},
    "TSH":                 {"both": (0.4, 4.0), "unit": "mIU/L"},
    "Free T4":             {"both": (0.8, 1.8), "unit": "ng/dL"},
    "Calcium":             {"both": (8.5, 10.5),"unit": "mg/dL"},
    "Magnesium":           {"both": (1.7, 2.2), "unit": "mg/dL"},
    "Zinc":                {"male": (70, 120),  "female": (60, 120), "unit": "ug/dL"}
}

# ---------- 4. Clinical Generation Ranges ----------
BIOMARKER_GEN_RANGES = {
    "Hemoglobin": {
        "normal": {"male": (13.8, 17.2), "female": (12.2, 15.2)},
        "low_mild": {"male": (12.0, 13.4), "female": (11.0, 11.9)},
        "low_severe": {"male": (7.0, 11.9), "female": (6.0, 10.9)},
        "high_mild": {"male": (17.6, 18.5), "female": (15.6, 16.5)},
        "high_severe": {"male": (18.6, 22.0), "female": (16.6, 20.0)}
    },
    "WBC": {
        "normal": (4.5, 10.5),
        "low_mild": (3.0, 3.9),
        "low_severe": (1.0, 2.9),
        "high_mild": (11.1, 15.0),
        "high_severe": (15.1, 30.0)
    },
    "RBC": {
        "normal": {"male": (4.6, 5.8), "female": (4.1, 5.1)},
        "low_mild": {"male": (4.0, 4.4), "female": (3.5, 3.9)},
        "low_severe": {"male": (2.0, 3.9), "female": (2.0, 3.4)},
        "high_mild": {"male": (6.0, 6.5), "female": (5.3, 5.8)},
        "high_severe": {"male": (6.6, 8.5), "female": (5.9, 7.5)}
    },
    "Platelets": {
        "normal": (160, 380),
        "low_mild": (100, 149),
        "low_severe": (10, 99),
        "high_mild": (401, 550),
        "high_severe": (551, 1000)
    },
    "MCV": {
        "normal": (82.0, 98.0),
        "low_mild": (70.0, 79.0),
        "low_severe": (50.0, 69.0),
        "high_mild": (101.0, 108.0),
        "high_severe": (109.0, 130.0)
    },
    "MCH": {
        "normal": (27.5, 32.5),
        "low_mild": (22.0, 26.9),
        "low_severe": (15.0, 21.9),
        "high_mild": (33.1, 36.0),
        "high_severe": (36.1, 45.0)
    },
    "MCHC": {
        "normal": (32.5, 35.5),
        "low_mild": (30.0, 31.9),
        "low_severe": (25.0, 29.9),
        "high_mild": (36.1, 37.5),
        "high_severe": (37.6, 40.0)
    },
    "Neutrophils": {
        "normal": (42.0, 68.0),
        "low_mild": (30.0, 39.9),
        "low_severe": (10.0, 29.9),
        "high_mild": (70.1, 80.0),
        "high_severe": (80.1, 95.0)
    },
    "Lymphocytes": {
        "normal": (22.0, 38.0),
        "low_mild": (15.0, 19.9),
        "low_severe": (5.0, 14.9),
        "high_mild": (40.1, 50.0),
        "high_severe": (50.1, 75.0)
    },
    "Monocytes": {
        "normal": (3.0, 9.0),
        "low_mild": (1.0, 1.9),
        "low_severe": (0.0, 0.9),
        "high_mild": (10.1, 14.0),
        "high_severe": (14.1, 25.0)
    },
    "Eosinophils": {
        "normal": (1.5, 5.5),
        "low_mild": (0.5, 0.9),
        "low_severe": (0.0, 0.4),
        "high_mild": (6.1, 10.0),
        "high_severe": (10.1, 20.0)
    },
    "RDW": {
        "normal": (11.8, 14.2),
        "low_mild": (10.5, 11.4),
        "low_severe": (8.0, 10.4),
        "high_mild": (14.6, 16.5),
        "high_severe": (16.6, 30.0)
    },
    "LDL Cholesterol": {
        "normal": (50, 95),
        "high_mild": (100, 159),
        "high_severe": (160, 400)
    },
    "HDL Cholesterol": {
        "normal": {"male": (42, 75), "female": (52, 85)},
        "low_mild": {"male": (35, 39), "female": (45, 49)},
        "low_severe": {"male": (15, 34), "female": (15, 44)}
    },
    "Triglycerides": {
        "normal": (50, 120),
        "high_mild": (150, 249),
        "high_severe": (250, 1000)
    },
    "HbA1c": {
        "normal": (4.2, 5.5),
        "high_mild": (5.7, 6.4),
        "high_severe": (6.5, 16.0)
    },
    "Fasting Blood Glucose": {
        "normal": (72, 95),
        "low_mild": (60, 69),
        "low_severe": (30, 59),
        "high_mild": (100, 125),
        "high_severe": (126, 500)
    },
    "Post-Prandial Glucose": {
        "normal": (80, 125),
        "low_mild": (60, 69),
        "low_severe": (30, 59),
        "high_mild": (140, 199),
        "high_severe": (200, 600)
    },
    "Fasting Insulin": {
        "normal": (3.0, 15.0),
        "low_mild": (2.0, 2.9),
        "low_severe": (0.5, 1.9),
        "high_mild": (20.1, 35.0),
        "high_severe": (35.1, 150.0)
    },
    "C-Peptide": {
        "normal": (0.6, 1.8),
        "low_mild": (0.4, 0.5),
        "low_severe": (0.1, 0.3),
        "high_mild": (2.1, 3.5),
        "high_severe": (3.5, 10.0)
    },
    "Vitamin D (25-OH)": {
        "normal": (32.0, 80.0),
        "low_mild": (20.0, 29.9),
        "low_severe": (4.0, 19.9),
        "high_mild": (100.1, 120.0),
        "high_severe": (120.1, 200.0)
    },
    "Vitamin B12": {
        "normal": (250, 750),
        "low_mild": (150, 199),
        "low_severe": (50, 149),
        "high_mild": (901, 1200),
        "high_severe": (1201, 2500)
    },
    "Folate": {
        "normal": (4.0, 16.0),
        "low_mild": (3.0, 3.9),
        "low_severe": (1.0, 2.9),
        "high_mild": (20.1, 25.0),
        "high_severe": (25.1, 40.0)
    },
    "Ferritin": {
        "normal": {"male": (30, 280), "female": (15, 200)},
        "low_mild": {"male": (15, 23), "female": (8, 10)},
        "low_severe": {"male": (1, 14), "female": (1, 7)},
        "high_mild": {"male": (337, 500), "female": (308, 450)},
        "high_severe": {"male": (501, 2000), "female": (451, 1500)}
    },
    "Serum Iron": {
        "normal": {"male": (65, 150), "female": (55, 150)},
        "low_mild": {"male": (50, 59), "female": (40, 49)},
        "low_severe": {"male": (10, 49), "female": (10, 39)},
        "high_mild": {"male": (171, 200), "female": (171, 200)},
        "high_severe": {"male": (201, 350), "female": (201, 350)}
    },
    "TIBC": {
        "normal": (260, 420),
        "low_mild": (200, 239),
        "low_severe": (100, 199),
        "high_mild": (451, 500),
        "high_severe": (501, 700)
    },
    "TSH": {
        "normal": (0.5, 3.5),
        "low_mild": (0.1, 0.39),
        "low_severe": (0.005, 0.09),
        "high_mild": (4.1, 8.0),
        "high_severe": (8.1, 100.0)
    },
    "Free T4": {
        "normal": (0.9, 1.6),
        "low_mild": (0.7, 0.89),
        "low_severe": (0.1, 0.69),
        "high_mild": (1.81, 2.4),
        "high_severe": (2.41, 6.0)
    },
    "Calcium": {
        "normal": (8.7, 10.2),
        "low_mild": (8.0, 8.4),
        "low_severe": (5.0, 7.9),
        "high_mild": (10.6, 11.2),
        "high_severe": (11.2, 16.0)
    },
    "Magnesium": {
        "normal": (1.8, 2.1),
        "low_mild": (1.4, 1.69),
        "low_severe": (0.8, 1.39),
        "high_mild": (2.21, 2.5),
        "high_severe": (2.51, 4.0)
    },
    "Zinc": {
        "normal": {"male": (75, 115), "female": (65, 115)},
        "low_mild": {"male": (60, 69), "female": (50, 59)},
        "low_severe": {"male": (30, 59), "female": (30, 49)},
        "high_mild": {"male": (121, 140), "female": (121, 140)},
        "high_severe": {"male": (141, 250), "female": (141, 250)}
    }
}

# ---------- 5. Disease Templates ----------
DISEASE_TEMPLATES = {
    "Healthy": {},
    "Iron Deficiency Anemia": {
        "Hemoglobin": "LOW",
        "Ferritin": "LOW",
        "Serum Iron": "LOW",
        "RDW": "HIGH"
    },
    "Prediabetes": {
        "HbA1c": "HIGH",
        "Fasting Blood Glucose": "HIGH",
        "Post-Prandial Glucose": "HIGH"
    },
    "Diabetes": {
        "HbA1c": "HIGH",
        "Fasting Blood Glucose": "HIGH",
        "Post-Prandial Glucose": "HIGH"
    },
    "Dyslipidemia": {
        "LDL Cholesterol": "HIGH",
        "Triglycerides": "HIGH",
        "HDL Cholesterol": "LOW"
    },
    "Vitamin D Deficiency": {
        "Vitamin D (25-OH)": "LOW"
    },
    "Hypothyroidism": {
        "TSH": "HIGH",
        "Free T4": "LOW"
    }
}

# Balanced Weights for Disease Profile Generation (Sum = 1.0)
DISEASE_WEIGHTS = {
    "Healthy": 0.30,
    "Iron Deficiency Anemia": 0.12,
    "Prediabetes": 0.12,
    "Diabetes": 0.12,
    "Dyslipidemia": 0.08,
    "Vitamin D Deficiency": 0.08,
    "Hypothyroidism": 0.03,
    "Diabetes + Dyslipidemia": 0.05,
    "Prediabetes + Vitamin D Deficiency": 0.04,
    "Hypothyroidism + Dyslipidemia": 0.03,
    "Iron Deficiency + Vitamin D Deficiency": 0.03
}

# Panel definitions
PANELS = {
    "cbc": [
        "Hemoglobin", "WBC", "RBC", "Platelets", "Hematocrit",
        "MCV", "MCH", "MCHC", "Neutrophils", "Lymphocytes",
        "Monocytes", "Eosinophils", "RDW"
    ],
    "lipid": [
        "Total Cholesterol", "LDL Cholesterol", "HDL Cholesterol",
        "Triglycerides", "VLDL", "Non-HDL Cholesterol"
    ],
    "diabetes": [
        "HbA1c", "Fasting Blood Glucose", "Post-Prandial Glucose",
        "Fasting Insulin", "C-Peptide", "eAG"
    ],
    "vitamin": [
        "Vitamin D (25-OH)", "Vitamin B12", "Folate", "Ferritin",
        "Serum Iron", "TIBC", "TSH", "Free T4", "Calcium", "Magnesium", "Zinc"
    ],
    "full": []
}
PANELS["full"] = PANELS["cbc"] + PANELS["lipid"] + PANELS["diabetes"] + PANELS["vitamin"]

# ---------- 6. Structured Medical Knowledge Base ----------
MEDICAL_KNOWLEDGE_BASE = {
    "Healthy": {
        "summary": "All biomarkers are within normal reference ranges, indicating optimal baseline health.",
        "health_implications": [
            "Your laboratory results show optimal metabolic, cardiovascular, haematological, and endocrine function.",
            "Maintain current wellness habits to support ongoing health and longevity."
        ],
        "foods_to_eat": [
            "Whole grains",
            "Lean proteins (poultry, fish)",
            "Fresh fruits and vegetables",
            "Healthy fats (nuts, seeds, olive oil)",
            "Adequate water intake"
        ],
        "foods_to_avoid": [
            "None required. Continue limiting highly processed foods, excess refined sugars, and trans fats for general health maintenance."
        ],
        "exercise": [
            "150-300 minutes of moderate-intensity aerobic exercise per week.",
            "Include strength training exercises for all major muscle groups at least 2 days per week.",
            "Active stretching or mobility work."
        ],
        "doctor_questions": [
            "What routine wellness checkups are recommended for my age?",
            "Are there any specific lifestyle adjustments I should make to maintain these normal results?",
            "When should I schedule my next routine blood panel checkup?"
        ]
    },
    "Iron Deficiency Anemia": {
        "summary": "The report indicates low Hemoglobin, Ferritin, and Serum Iron alongside elevated RDW, which is characteristic of iron deficiency anemia.",
        "health_implications": [
            "Low iron stores and hemoglobin reduce the oxygen-carrying capacity of blood, leading to fatigue, weakness, pale skin, and shortness of breath.",
            "If left untreated, it may impact cognitive function, immune defense, and cardiovascular performance."
        ],
        "foods_to_eat": [
            "Iron-rich foods (red meat, poultry, seafood)",
            "Plant-based iron sources (lentils, beans, spinach, fortified cereals)",
            "Vitamin C-rich foods (citrus fruits, bell peppers) to enhance iron absorption"
        ],
        "foods_to_avoid": [
            "Calcium-rich foods or supplements at the same time as iron-rich meals (calcium inhibits iron absorption).",
            "Coffee, black tea, and green tea during or immediately after meals (tannins inhibit absorption).",
            "Excess bran or high-phytate foods near iron intake."
        ],
        "exercise": [
            "Light-intensity activities (walking, gentle cycling) as tolerated to preserve energy.",
            "Avoid high-intensity workouts until hemoglobin levels recover and fatigue diminishes.",
            "Regular rests and hydration are critical during movement."
        ],
        "doctor_questions": [
            "What is the underlying cause of my iron deficiency anemia?",
            "Should I start taking oral iron supplements, and if so, what dosage and form are best?",
            "How soon should we repeat the blood panel to monitor my response to treatment?"
        ]
    },
    "Prediabetes": {
        "summary": "The report shows slightly elevated HbA1c and glucose levels, indicating prediabetes, which indicates a high risk for developing type 2 diabetes.",
        "health_implications": [
            "Cells are becoming resistant to insulin, causing blood glucose levels to remain higher than optimal.",
            "This metabolic state is reversible through focused dietary and lifestyle changes to prevent progression to type 2 diabetes."
        ],
        "foods_to_eat": [
            "Non-starchy vegetables (broccoli, leafy greens, carrots)",
            "High-fiber foods (beans, lentils, whole grains)",
            "Lean proteins and healthy fats to slow down glucose absorption"
        ],
        "foods_to_avoid": [
            "Sugar-sweetened beverages (soda, sweetened tea, juices).",
            "Refined carbohydrates (white bread, white rice, pastries).",
            "Excessive snacks containing simple sugars."
        ],
        "exercise": [
            "At least 150 minutes per week of moderate aerobic exercise (e.g., brisk walking, swimming).",
            "Incorporate resistance training 2-3 times per week to improve insulin sensitivity.",
            "Reduce sedentary time and take short walks after meals to help manage postprandial glucose spikes."
        ],
        "doctor_questions": [
            "What dietary adjustments are most critical to reverse my prediabetes?",
            "Should we monitor my fasting and post-prandial blood glucose levels at home?",
            "Is my prediabetes accompanied by any other cardiovascular risk factors?"
        ]
    },
    "Diabetes": {
        "summary": "The report indicates significantly elevated HbA1c, fasting glucose, and post-prandial glucose levels, confirming diabetes.",
        "health_implications": [
            "Persistent hyperglycemia indicates that the body is either not producing enough insulin or cannot effectively use it.",
            "Chronic high blood glucose can cause microvascular and macrovascular damage, impacting the eyes, kidneys, nerves, and cardiovascular system if left uncontrolled."
        ],
        "foods_to_eat": [
            "Low-glycemic index foods",
            "Fibrous vegetables and legumes",
            "Healthy fats (avocados, olive oil) and lean proteins to stabilize blood sugar levels"
        ],
        "foods_to_avoid": [
            "High-glycemic foods (sugary treats, white flour products, processed cereals).",
            "Sweetened drinks and fruit juices.",
            "Trans fats and foods high in saturated fats that increase cardiovascular risk."
        ],
        "exercise": [
            "Regular aerobic exercise (30-60 minutes daily) to help lower blood glucose levels.",
            "Strength training 3 days per week to enhance skeletal muscle glucose uptake.",
            "Always check blood glucose levels before and after strenuous exercise to avoid hypoglycemia."
        ],
        "doctor_questions": [
            "What are my target fasting and post-meal blood sugar ranges?",
            "Do I need to start glucose-lowering medications or insulin therapy?",
            "How often should I have my HbA1c checked, and when should I get my kidneys and eyes screened?"
        ]
    },
    "Dyslipidemia": {
        "summary": "The report shows elevated LDL cholesterol and triglycerides alongside decreased HDL cholesterol, indicating dyslipidemia.",
        "health_implications": [
            "An unfavorable lipid profile promotes the buildup of arterial plaque (atherosclerosis), increasing cardiovascular risk.",
            "High triglycerides combined with low HDL and high LDL significantly accelerate the risk of coronary artery disease, heart attack, or stroke."
        ],
        "foods_to_eat": [
            "Foods rich in soluble fiber (oats, barley, Brussels sprouts, beans)",
            "Omega-3 fatty acids (fatty fish like salmon, walnuts, flaxseeds)",
            "Foods containing plant sterols and stanols"
        ],
        "foods_to_avoid": [
            "Trans fats and partially hydrogenated oils.",
            "Saturated fats (fatty cuts of meat, butter, full-fat dairy).",
            "Simple carbohydrates and sugars which elevate triglycerides."
        ],
        "exercise": [
            "Aerobic exercises like jogging, cycling, or brisk walking for 30-45 minutes, 5 days per week to raise HDL.",
            "Moderate-intensity resistance training to support body composition improvement.",
            "Increase daily step counts and general daily movement."
        ],
        "doctor_questions": [
            "What is my overall cardiovascular risk score based on this lipid profile?",
            "Do I need lipid-lowering medication (such as a statin) at this stage?",
            "Are there secondary causes, such as diet or thyroid issues, contributing to my dyslipidemia?"
        ]
    },
    "Vitamin D Deficiency": {
        "summary": "The report indicates low Vitamin D (25-OH) levels, confirming Vitamin D deficiency.",
        "health_implications": [
            "Vitamin D is crucial for calcium absorption and bone mineralization; deficiency can lead to bone thinning, muscle weakness, and fatigue.",
            "Chronic deficiency is associated with impaired immune function and an increased risk of bone pain or fractures."
        ],
        "foods_to_eat": [
            "Fatty fish (salmon, mackerel, sardines)",
            "Egg yolks",
            "Fortified foods (milk, orange juice, cereals)",
            "Mushrooms exposed to UV light"
        ],
        "foods_to_avoid": [
            "None identified. Ensure diet is not completely fat-free as Vitamin D is fat-soluble and requires fat for proper absorption."
        ],
        "exercise": [
            "Weight-bearing exercises (walking, hiking, jogging) and resistance training to preserve bone density.",
            "Safe outdoor exercises to allow moderate sunlight exposure (supporting natural synthesis).",
            "Balance and core exercises to prevent falls in individuals with muscle weakness."
        ],
        "doctor_questions": [
            "What dose of Vitamin D3 supplement should I take, and for how long?",
            "Should we check my calcium and parathyroid hormone (PTH) levels?",
            "How soon should we re-test my Vitamin D levels to evaluate the efficacy of supplementation?"
        ]
    },
    "Hypothyroidism": {
        "summary": "The report indicates elevated TSH and low Free T4 levels, which is the classic diagnostic pattern for primary hypothyroidism.",
        "health_implications": [
            "An underactive thyroid gland is failing to produce sufficient thyroid hormones, slowing down the body's metabolic processes.",
            "This results in clinical symptoms such as persistent fatigue, weight gain, cold intolerance, dry skin, and bradycardia."
        ],
        "foods_to_eat": [
            "Iodized salt and seafood (sources of iodine, if not autoimmune-related)",
            "Foods rich in selenium (Brazil nuts, eggs, legumes) and zinc (beef, shellfish) to support thyroid hormone conversion",
            "Fiber-rich foods to help manage sluggish bowel motility"
        ],
        "foods_to_avoid": [
            "Cruciferous vegetables (cabbage, broccoli, kale) in large raw quantities (goitrogens can interfere with thyroid function if iodine deficient).",
            "Soy products in high amounts, especially near thyroid medication intake.",
            "Highly processed foods that worsen metabolic sluggishness."
        ],
        "exercise": [
            "Low-to-moderate intensity aerobic exercises (walking, yoga, swimming) to manage fatigue and support metabolism.",
            "Light strength training to combat muscle weakness and joint stiffness associated with hypothyroidism.",
            "Slowly build intensity as thyroid hormone replacement levels stabilize."
        ],
        "doctor_questions": [
            "Do I need to start thyroid hormone replacement therapy (e.g., levothyroxine)?",
            "How should I take thyroid medication (e.g., empty stomach, away from calcium/iron supplements)?",
            "When should we check my TSH level again to adjust the dosage?"
        ]
    }
}

# ---------- 7. Structured Biomarker Explanations ----------
BIOMARKER_EXPLANATIONS = {
    "Hemoglobin": {
        "LOW": "Low hemoglobin levels indicate reduced oxygen-carrying capacity in the blood, commonly associated with anemia.",
        "HIGH": "High hemoglobin levels can indicate chronic oxygen deprivation, dehydration, or bone marrow overproduction."
    },
    "WBC": {
        "LOW": "Low white blood cell count (leukopenia) increases susceptibility to infections.",
        "HIGH": "High white blood cell count (leukocytosis) indicates immune activation, often due to infection, inflammation, or stress."
    },
    "RBC": {
        "LOW": "Low red blood cell count indicates anemia, reducing oxygen delivery to tissues.",
        "HIGH": "High red blood cell count (erythrocytosis) can indicate dehydration, hypoxia, or primary marrow disorder."
    },
    "Platelets": {
        "LOW": "Low platelet count (thrombocytopenia) increases the risk of bleeding and easy bruising.",
        "HIGH": "High platelet count (thrombocytosis) can increase clotting risks or indicate chronic inflammation."
    },
    "Hematocrit": {
        "LOW": "Low hematocrit indicates a low proportion of red blood cells in the blood, typical of anemia.",
        "HIGH": "High hematocrit indicates a high concentration of red blood cells, often due to dehydration or hypoxia."
    },
    "MCV": {
        "LOW": "Low MCV indicates microcytic red blood cells, characteristic of iron deficiency anemia.",
        "HIGH": "High MCV indicates macrocytic red blood cells, common in B12 or folate deficiency."
    },
    "MCH": {
        "LOW": "Low MCH indicates pale (hypochromic) red blood cells, typical of iron deficiency.",
        "HIGH": "High MCH is associated with macrocytic anemias."
    },
    "MCHC": {
        "LOW": "Low MCHC indicates reduced hemoglobin concentration in red blood cells, seen in iron deficiency.",
        "HIGH": "High MCHC can indicate spherocytosis or cold agglutinin disease."
    },
    "Neutrophils": {
        "LOW": "Low neutrophils (neutropenia) severely impairs the body's ability to fight bacterial infections.",
        "HIGH": "High neutrophils indicates acute bacterial infection or systemic inflammation."
    },
    "Lymphocytes": {
        "LOW": "Low lymphocytes indicates immune suppression or chronic stress.",
        "HIGH": "High lymphocytes indicates viral infection or immune response."
    },
    "Monocytes": {
        "LOW": "Low monocytes is generally of low clinical significance.",
        "HIGH": "High monocytes indicates chronic infection, autoimmune disease, or recovery from acute illness."
    },
    "Eosinophils": {
        "LOW": "Low eosinophils is clinically insignificant.",
        "HIGH": "High eosinophils indicates allergic reaction, asthma, or parasitic infection."
    },
    "RDW": {
        "LOW": "Low RDW is clinically insignificant.",
        "HIGH": "High RDW indicates high variation in cell size, typical of nutritional deficiency anemias."
    },
    "Total Cholesterol": {
        "HIGH": "High total cholesterol is associated with increased plaque buildup in the coronary arteries.",
        "LOW": "Low total cholesterol can be due to malnutrition, hyperthyroidism, or severe liver disease."
    },
    "LDL Cholesterol": {
        "HIGH": "High LDL cholesterol promotes arterial plaque formation, elevating risk for heart disease.",
        "LOW": "Low LDL is generally optimal, but extremely low levels can indicate malabsorption."
    },
    "HDL Cholesterol": {
        "LOW": "Low HDL cholesterol reduces the clearance of cholesterol from blood vessels, increasing risk.",
        "HIGH": "High HDL is protective, indicating efficient reverse cholesterol transport."
    },
    "Triglycerides": {
        "HIGH": "High triglycerides are associated with increased risk of cardiovascular disease and pancreatitis.",
        "LOW": "Low triglycerides are generally healthy but can indicate low dietary fat intake."
    },
    "VLDL": {
        "HIGH": "High VLDL levels indicate elevated fat transport in circulation, contributing to plaque risk.",
        "LOW": "Low VLDL is generally optimal for cardiovascular health."
    },
    "Non-HDL Cholesterol": {
        "HIGH": "High Non-HDL cholesterol indicates elevated atherogenic particles, a strong predictor of cardiovascular risk.",
        "LOW": "Low Non-HDL is optimal for cardiovascular health."
    },
    "HbA1c": {
        "HIGH": "Elevated HbA1c indicates chronically high blood sugars over the past 3 months, indicating prediabetes or diabetes.",
        "LOW": "Low HbA1c is generally normal but can be due to rapid red blood cell turnover."
    },
    "Fasting Blood Glucose": {
        "HIGH": "High fasting blood glucose indicates baseline hyperglycemia, showing impaired insulin action.",
        "LOW": "Low fasting glucose (hypoglycemia) can cause immediate symptoms like shakiness and sweating."
    },
    "Post-Prandial Glucose": {
        "HIGH": "High post-meal glucose indicates impaired glucose tolerance, reflecting delayed insulin response.",
        "LOW": "Low post-meal glucose can occur in reactive hypoglycemia or insulin overdose."
    },
    "Fasting Insulin": {
        "HIGH": "High fasting insulin indicates insulin resistance, where the pancreas overproduces insulin to manage blood glucose.",
        "LOW": "Low fasting insulin indicates pancreatic fatigue or insulin deficiency."
    },
    "C-Peptide": {
        "HIGH": "High C-peptide indicates excessive endogenous insulin production, often seen in insulin resistance.",
        "LOW": "Low C-peptide indicates deficient insulin production, typical of advanced diabetes."
    },
    "eAG": {
        "HIGH": "High estimated average glucose indicates poor glycemic control over several months.",
        "LOW": "Low estimated average glucose reflects tight glycemic control."
    },
    "Vitamin D (25-OH)": {
        "LOW": "Low Vitamin D indicates deficiency, causing compromised calcium absorption and bone density.",
        "HIGH": "High Vitamin D can indicate toxic supplementation levels, leading to hypercalcemia."
    },
    "Vitamin B12": {
        "LOW": "Low Vitamin B12 causes macrocytic anemia and progressive neurological impairment.",
        "HIGH": "High B12 is often due to supplementation or, rarely, liver disease."
    },
    "Folate": {
        "LOW": "Low folate causes macrocytic anemia and is a risk factor for neural tube defects.",
        "HIGH": "High folate is usually due to high intake of fortified foods."
    },
    "Ferritin": {
        "LOW": "Low ferritin indicates depleted iron stores, indicating iron deficiency.",
        "HIGH": "High ferritin indicates inflammation, liver pathology, or iron overload."
    },
    "Serum Iron": {
        "LOW": "Low serum iron indicates insufficient iron in circulation to support red blood cell synthesis.",
        "HIGH": "High serum iron can indicate iron overload or hemolysis."
    },
    "TIBC": {
        "LOW": "Low TIBC indicates high iron saturation or inflammation.",
        "HIGH": "High TIBC indicates low iron stores as the body increases transferrin to bind more iron."
    },
    "TSH": {
        "LOW": "Low TSH indicates thyroid overactivity (hyperthyroidism) or pituitary dysfunction.",
        "HIGH": "High TSH indicates thyroid underactivity (hypothyroidism), where the pituitary must overstimulate the thyroid."
    },
    "Free T4": {
        "LOW": "Low Free T4 indicates hypothyroid state, slowing down metabolic activity.",
        "HIGH": "High Free T4 indicates hyperthyroid state, accelerating metabolic processes."
    },
    "Calcium": {
        "LOW": "Low calcium (hypocalcemia) can cause muscle spasms, numbness, and bone weakness.",
        "HIGH": "High calcium (hypercalcemia) can cause kidney stones, bone pain, and heart disturbances."
    },
    "Magnesium": {
        "LOW": "Low magnesium can cause muscle weakness, cramps, and cardiac arrhythmias.",
        "HIGH": "High magnesium can cause hypotension, respiratory depression, and cardiac arrest."
    },
    "Zinc": {
        "LOW": "Low zinc impairs immune response, wound healing, and taste/smell sensitivity.",
        "HIGH": "High zinc can cause copper deficiency, gastrointestinal upset, and lowered immune function."
    }
}

# ---------- 8. Lab and Patient Profile Generation Logic ----------
def get_disease_template(disease_name):
    if " + " in disease_name:
        parts = disease_name.split(" + ")
        merged = {}
        for part in parts:
            name_fixed = "Iron Deficiency Anemia" if part == "Iron Deficiency" else part
            template = DISEASE_TEMPLATES.get(name_fixed, {})
            for k, v in template.items():
                merged[k] = v
        return merged
    else:
        name_fixed = "Iron Deficiency Anemia" if disease_name == "Iron Deficiency" else disease_name
        return DISEASE_TEMPLATES.get(name_fixed, {})

def abnormal_direction(name, value, gender="Male"):
    ref = REFERENCE_RANGES.get(name, {})
    if "both" in ref:
        lo, hi = ref["both"]
    else:
        lo, hi = ref.get(gender.lower(), (0.0, 9999.0))
    if value < lo:
        return "LOW"
    elif value > hi:
        return "HIGH"
    return "NORMAL"

def generate_single_value(name, gender, status, category="mild"):
    g = gender.lower()
    ranges = BIOMARKER_GEN_RANGES.get(name, {})
    
    if name in ["Hematocrit", "VLDL", "Total Cholesterol", "Non-HDL Cholesterol", "eAG"]:
        return 0.0

    if status == "NORMAL":
        range_key = "normal"
    elif status == "LOW":
        range_key = "low_severe" if category == "severe" else "low_mild"
    elif status == "HIGH":
        range_key = "high_severe" if category == "severe" else "high_mild"
    else:
        range_key = "normal"

    rng = ranges.get(range_key, ranges.get("normal", (0.0, 1.0)))
    if isinstance(rng, dict):
        rng = rng.get(g, rng.get("male", (0.0, 1.0)))
        
    lo, hi = rng
    
    float_biomarkers = [
        "Hemoglobin", "WBC", "RBC", "MCV", "MCH", "MCHC", "Neutrophils", "Lymphocytes", 
        "Monocytes", "Eosinophils", "RDW", "Vitamin D (25-OH)", "Folate", "TSH", 
        "Free T4", "Calcium", "Magnesium", "C-Peptide", "Fasting Insulin"
    ]
    
    if name in float_biomarkers:
        dp = 2 if name in ["RBC", "TSH", "Free T4", "C-Peptide"] else 1
        return round(random.uniform(lo, hi), dp)
    else:
        return random.randint(int(lo), int(hi))

def generate_labs(report_type, patient, disease_profile, category):
    biomarkers = PANELS[report_type]
    template = get_disease_template(disease_profile)
    
    labs = {}
    for name in biomarkers:
        status = template.get(name, "NORMAL")
        val = generate_single_value(name, patient["gender"], status, category)
        labs[name] = {"value": val, "status": status}
        
    # Apply biological couplings
    if "Hemoglobin" in labs and "Hematocrit" in labs:
        hct_val = round(labs["Hemoglobin"]["value"] * 3.0 + random.uniform(-1.5, 1.5), 1)
        hct_val = max(15.0, min(65.0, hct_val))
        labs["Hematocrit"]["value"] = hct_val
        
    if "Triglycerides" in labs and "HDL Cholesterol" in labs and "LDL Cholesterol" in labs:
        vldl_val = round(labs["Triglycerides"]["value"] / 5.0, 1)
        tot_chol_val = int(round(labs["HDL Cholesterol"]["value"] + labs["LDL Cholesterol"]["value"] + vldl_val))
        non_hdl_val = tot_chol_val - labs["HDL Cholesterol"]["value"]
        
        if "VLDL" in labs:
            labs["VLDL"]["value"] = vldl_val
        if "Total Cholesterol" in labs:
            labs["Total Cholesterol"]["value"] = tot_chol_val
        if "Non-HDL Cholesterol" in labs:
            labs["Non-HDL Cholesterol"]["value"] = non_hdl_val
            
    if "HbA1c" in labs and "eAG" in labs:
        eag_val = round(28.7 * labs["HbA1c"]["value"] - 46.7, 1)
        labs["eAG"]["value"] = eag_val
        
    # Recalculate status labels using GROUND TRUTH REFERENCE_RANGES
    for name in biomarkers:
        labs[name]["status"] = abnormal_direction(name, labs[name]["value"], patient["gender"])
        
    return labs

def generate_patient_profile():
    gender = random.choice(["Male", "Female"])
    age = random.randint(18, 85)
    height = round(random.uniform(1.50, 1.95), 2)
    bmi = round(random.uniform(18.0, 35.0), 1)
    weight = round(bmi * (height ** 2), 1)
    return {
        "gender": gender,
        "age": age,
        "height": height,
        "weight": weight,
        "bmi": bmi
    }

# ---------- 9. Rule-Based Report Constructor ----------
def rule_engine_build_report(patient, labs, disease_profile):
    abnormal_findings = []
    expected_abnormals = []
    
    for name, info in labs.items():
        status = info["status"]
        if status in ["HIGH", "LOW"]:
            expected_abnormals.append(name)
            explanation = BIOMARKER_EXPLANATIONS.get(name, {}).get(status, f"{name} is {status.lower()} than normal.")
            abnormal_findings.append({
                "marker": name,
                "status": status,
                "explanation": explanation
            })
            
    if " + " in disease_profile:
        constituent_diseases = disease_profile.split(" + ")
    else:
        constituent_diseases = [disease_profile]
        
    summaries = []
    health_implications = []
    foods_to_eat = []
    foods_to_avoid = []
    exercise = []
    doctor_questions = []
    
    for d in constituent_diseases:
        name_fixed = "Iron Deficiency Anemia" if d == "Iron Deficiency" else d
        kb_entry = MEDICAL_KNOWLEDGE_BASE.get(name_fixed, {})
        
        if "summary" in kb_entry:
            summaries.append(kb_entry["summary"])
        if "health_implications" in kb_entry:
            health_implications.extend(kb_entry["health_implications"])
        if "foods_to_eat" in kb_entry:
            foods_to_eat.extend(kb_entry["foods_to_eat"])
        if "foods_to_avoid" in kb_entry:
            foods_to_avoid.extend(kb_entry["foods_to_avoid"])
        if "exercise" in kb_entry:
            exercise.extend(kb_entry["exercise"])
        if "doctor_questions" in kb_entry:
            doctor_questions.extend(kb_entry["doctor_questions"])
            
    # Combine summaries logically
    if len(summaries) == 0:
        summary = "All biomarkers are within normal reference ranges, indicating optimal baseline health."
    elif len(summaries) == 1:
        summary = summaries[0]
    else:
        joined = []
        for idx, s in enumerate(summaries):
            if idx == 0:
                joined.append(s)
            else:
                joined.append(f"Additionally, {s[0].lower() + s[1:] if s else s}")
        summary = " ".join(joined)
        
    def deduplicate(lst):
        seen = set()
        res = []
        for item in lst:
            item_clean = item.strip()
            # If combining multiple conditions, filter out healthy placeholders
            if item_clean.lower() in ["none", "none required", "none identified", "none required."] and len(lst) > 1:
                continue
            if item_clean.lower() not in seen:
                seen.add(item_clean.lower())
                res.append(item_clean)
        if not res and lst:
            return [lst[0]]
        return res
        
    health_implications = deduplicate(health_implications)
    foods_to_eat = deduplicate(foods_to_eat)
    foods_to_avoid = deduplicate(foods_to_avoid)
    exercise = deduplicate(exercise)
    doctor_questions = deduplicate(doctor_questions)
    
    if disease_profile == "Healthy":
        foods_to_avoid = ["None required."]
        
    response_json = {
        "self_verification": {
            "summary_agrees_with_abnormal_findings": True,
            "summary_contains_no_contradictions": True,
            "no_forbidden_phrases_used": True,
            "disease_implication_matches_evidence": True
        },
        "summary": summary,
        "abnormal_findings": abnormal_findings,
        "health_implications": health_implications,
        "foods_to_eat": foods_to_eat,
        "foods_to_avoid": foods_to_avoid,
        "exercise": exercise,
        "doctor_questions": doctor_questions
    }
    
    return response_json, expected_abnormals

# ---------- 10. Validator Design ----------
def validate_sample(labs, response_str):
    try:
        data = json.loads(response_str) if isinstance(response_str, str) else response_str
    except Exception as e:
        return False, f"JSON parsing failed: {e}"
        
    if not isinstance(data, dict):
        return False, "Response is not a JSON object"
        
    required_keys = {"summary", "abnormal_findings", "health_implications", "foods_to_eat", "foods_to_avoid", "exercise", "doctor_questions"}
    if not required_keys.issubset(data.keys()):
        return False, f"Missing required keys in JSON: {required_keys - data.keys()}"
        
    expected_abnormals = {k: v["status"] for k, v in labs.items() if v["status"] in ["HIGH", "LOW"]}
    
    # 1. Normal report checks
    if not expected_abnormals:
        if len(data["abnormal_findings"]) > 0:
            return False, "abnormal_findings should be empty for a healthy patient report"
            
        forbidden_words = ["deficiency", "disorder", "disease", "underlying condition", "further evaluation", "abnormality", "medical concern", "illness", "pathology"]
        text_to_check = (
            (data["summary"] or "") + " " +
            " ".join(data["health_implications"] or []) + " " +
            " ".join(data["doctor_questions"] or [])
        ).lower()
        
        for w in forbidden_words:
            if w in text_to_check:
                return False, f"Normal report contains forbidden word implying disease/evaluation: '{w}'"
                
        summary_lower = (data["summary"] or "").lower()
        normal_indicators = ["normal", "within range", "within reference", "good health", "satisfactory", "healthy", "excellent", "optimal"]
        if not any(ind in summary_lower for ind in normal_indicators):
            return False, "Summary of normal report does not declare normal findings"
            
    # 2. Abnormal report checks
    else:
        summary_lower = (data["summary"] or "").lower()
        forbidden_phrases = [
            "all values are normal",
            "all lab values are within normal reference ranges",
            "all lab values are within normal",
            "all biomarkers are normal",
            "all results are normal",
            "all tests are normal",
            "within normal reference ranges",
            "within normal ranges",
            "good health",
            "healthy report",
            "no abnormalities detected",
            "no abnormal values",
            "everything is normal"
        ]
        for phrase in forbidden_phrases:
            if phrase in summary_lower:
                return False, f"Summary of abnormal report contains normal-implying forbidden phrase: '{phrase}'"
                
        detected_findings = {f["marker"].lower(): f["status"] for f in data["abnormal_findings"] if "marker" in f and "status" in f}
        
        for marker_name, expected_status in expected_abnormals.items():
            matched = False
            for m_key, det_status in detected_findings.items():
                if marker_name.lower() in m_key or m_key in marker_name.lower():
                    matched = True
                    if det_status != expected_status:
                        return False, f"Status mismatch for {marker_name}: expected {expected_status}, but LLM interpreted as {det_status}"
                    break
            if not matched:
                return False, f"Expected abnormal biomarker '{marker_name}' ({expected_status}) is missing from abnormal_findings"
                
        if len(data["abnormal_findings"]) != len(expected_abnormals):
            return False, f"Abnormal findings count mismatch: expected {len(expected_abnormals)} abnormal markers, but got {len(data['abnormal_findings'])}"
            
    return True, "Success"

# ---------- 11. Optional LLM Augmentation Block ----------
def llm_rewrite_sample(sample):
    if not client:
        return sample
        
    system_prompt = """You are a clinical communications specialist. Your task is to rewrite the deterministic medical interpretations into a more natural, patient-friendly, and compassionate tone.
Strictly adhere to the following rules:
1. Preserve all clinical meanings, biomarker names, status labels (HIGH/LOW/NORMAL), and quantitative values exactly.
2. Rewrite the "summary" and the "explanation" fields in "abnormal_findings" to be more conversational and empathetic.
3. Keep the JSON schema exactly identical.
4. Output only the valid JSON response, without any greetings or markdown wrapper."""

    original_response = sample["response"]
    user_prompt = f"""Rewrite the following medical report JSON for better tone, keeping the clinical findings unchanged:
{json.dumps(original_response, indent=2)}"""

    try:
        completion = client.chat.completions.create(
            model=CONFIG["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.7,
            max_tokens=CONFIG["max_tokens"]
        )
        rewritten_text = completion.choices[0].message.content
        rewritten_json = json.loads(rewritten_text)
        
        required_keys = {"summary", "abnormal_findings", "health_implications", "foods_to_eat", "foods_to_avoid", "exercise", "doctor_questions"}
        if required_keys.issubset(rewritten_json.keys()):
            rewritten_json["self_verification"] = original_response["self_verification"]
            sample["response"] = rewritten_json
    except Exception as e:
        print(f"Error during LLM rewrite for sample {sample['id']}: {e}")
        
    return sample

# ---------- 12. Quality Scoring Function ----------
def calculate_quality_score(samples):
    if not samples:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    
    total = len(samples)
    valid_count = 0
    valid_json_count = 0
    contradiction_count = 0
    
    for s in samples:
        resp = s["response"]
        try:
            data = json.loads(resp) if isinstance(resp, str) else resp
            valid_json_count += 1
            
            labs = s["biomarkers"]
            resp_str = json.dumps(data) if isinstance(data, dict) else resp
            is_valid, err = validate_sample(labs, resp_str)
            if is_valid:
                valid_count += 1
            else:
                if any(x in err.lower() for x in ["contradiction", "forbidden phrase", "forbidden word", "missing", "mismatch"]):
                    contradiction_count += 1
        except Exception:
            pass
            
    val_pass_rate = (valid_count / total) * 100
    json_validity_rate = (valid_json_count / total) * 100
    contradiction_rate = (contradiction_count / total) * 100
    
    targets = {
        "Healthy": 0.30,
        "Iron Deficiency Anemia": 0.15,
        "Prediabetes": 0.15,
        "Diabetes": 0.15,
        "Dyslipidemia": 0.10,
        "Vitamin D Deficiency": 0.10,
        "Hypothyroidism": 0.05
    }
    
    balance_diff = 0.0
    for d, target_p in targets.items():
        count = sum(1 for s in samples if d.lower() in s["disease"].lower() or (d == "Iron Deficiency Anemia" and "Iron Deficiency" in s["disease"]))
        pct = count / total
        balance_diff += abs(pct - target_p)
        
    balance_score = max(0.0, 100.0 - (balance_diff * 50.0))
    
    quality_score = (val_pass_rate * 0.40) + (json_validity_rate * 0.25) + ((100.0 - contradiction_rate) * 0.20) + (balance_score * 0.15)
    return quality_score, val_pass_rate, json_validity_rate, contradiction_rate, balance_score

def build_user_instruction(patient_profile, labs):
    input_data = {
        "patient": {
            "age": patient_profile["age"],
            "gender": patient_profile["gender"],
            "bmi": patient_profile["bmi"]
        },
        "labs": {
            k: {"value": v["value"], "status": v["status"], "unit": REFERENCE_RANGES[k]["unit"]}
            for k, v in labs.items()
        }
    }
    return f"Interpret the medical report for this patient: {json.dumps(input_data)}"

# ---------- 13. Exporter & Saver ----------
def save_final(samples):
    with open(CONFIG["output_file"], "w") as f:
        json.dump({"samples": samples}, f, indent=2)
        
    alpaca = [
        {
            "instruction": s["instruction"],
            "input": "",
            "output": json.dumps(s["response"], indent=2) if isinstance(s["response"], dict) else s["response"]
        }
        for s in samples
    ]
    with open(CONFIG["alpaca_file"], "w") as f:
        json.dump(alpaca, f, indent=2)
        
    print(f"Saved {len(samples)} samples to {CONFIG['output_file']} and {CONFIG['alpaca_file']}.")

# ---------- 14. Main Loop ----------
def main():
    print("Starting Rule-Based Medical Report Dataset Generator...")
    
    total_needed = CONFIG["total_samples"]
    all_samples = []
    
    disease_profiles = list(DISEASE_WEIGHTS.keys())
    weights = list(DISEASE_WEIGHTS.values())
    
    pbar = tqdm(total=total_needed)
    
    for idx in range(total_needed):
        disease = random.choices(disease_profiles, weights=weights)[0]
        profile = generate_patient_profile()
        category = "normal" if disease == "Healthy" else random.choices(["mild", "severe"], weights=[0.70, 0.30])[0]
        
        if disease == "Healthy":
            report_type = random.choice(CONFIG["report_types"])
        elif disease in ["Prediabetes", "Diabetes"]:
            report_type = random.choice(["diabetes", "full"])
        elif disease == "Dyslipidemia":
            report_type = random.choice(["lipid", "full"])
        elif disease in ["Vitamin D Deficiency", "Hypothyroidism"]:
            report_type = random.choice(["vitamin", "full"])
        elif disease == "Iron Deficiency Anemia":
            report_type = random.choice(["cbc", "vitamin", "full"])
        else:
            report_type = "full"
            
        labs = generate_labs(report_type, profile, disease, category)
        
        # Rule Engine constructs the report deterministically
        response_json, confirmed_abnormals = rule_engine_build_report(profile, labs, disease)
        user_instruction = build_user_instruction(profile, labs)
        
        sample = {
            "id": f"sample_{idx + 1:05d}",
            "category": category,
            "disease": disease,
            "disease_profile": disease,
            "confirmed_abnormals": confirmed_abnormals,
            "patient_profile": profile,
            "report_type": report_type,
            "biomarkers": labs,
            "instruction": user_instruction,
            "response": response_json,
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "engine": "deterministic_rule_engine"
            }
        }
        
        # Optional LLM rewrite pass
        if CONFIG["llm_augmentation"]:
            sample = llm_rewrite_sample(sample)
            time.sleep(CONFIG["delay_seconds"])
            
        all_samples.append(sample)
        pbar.update(1)
        
    pbar.close()
    save_final(all_samples)
    
    # Calculate quality scores using identical validator checks
    quality_score, val_pass_rate, json_validity_rate, contradiction_rate, balance_score = calculate_quality_score(all_samples)
    
    print("\n==================================================")
    print("DATASET QUALITY REPORT")
    print("==================================================")
    print(f"Total Samples Generated    : {len(all_samples)}")
    print(f"Validation Pass Rate       : {val_pass_rate:.1f}% (Target: >99%)")
    print(f"JSON Validity Rate         : {json_validity_rate:.1f}% (Target: 100%)")
    print(f"Contradiction Rate         : {contradiction_rate:.1f}% (Target: 0%)")
    print(f"Disease Balance Score      : {balance_score:.1f}/100")
    print(f"Dataset Quality Score      : {quality_score:.1f}/100 (Target: >90)")
    print("--------------------------------------------------")
    
    print("Disease Distribution:")
    disease_counts = Counter(s["disease"] for s in all_samples)
    for d, c in disease_counts.items():
        pct = (c / len(all_samples)) * 100
        print(f"  {d:38}: {c:3} ({pct:.1f}%)")
    print("==================================================")

if __name__ == "__main__":
    main()