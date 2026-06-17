import json
import random
import os
import sys

def print_random_samples(file_path="medical_dataset.json", num_samples=5):
    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        print("Please generate the dataset first using 'python generate_dataset.py'.")
        sys.exit(1)
        
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading JSON from '{file_path}': {e}")
        sys.exit(1)
        
    samples = data.get("samples", [])
    if not samples:
        print("No samples found in the dataset.")
        sys.exit(1)
        
    actual_num = min(num_samples, len(samples))
    selected = random.sample(samples, actual_num)
    
    print("=" * 60)
    print(f"PRINTING {actual_num} RANDOM SAMPLES FROM '{file_path}'")
    print("=" * 60)
    
    for idx, s in enumerate(selected):
        resp = s.get("response", {})
        print(f"\n--- SAMPLE {idx + 1} ({s.get('id', 'N/A')} | Disease: {s.get('disease', 'N/A')} | Category: {s.get('category', 'normal').upper()}) ---")
        
        patient = s.get("patient_profile", {})
        print(f"Patient Profile     : Age {patient.get('age', 'N/A')}, Gender {patient.get('gender', 'N/A')}, BMI {patient.get('bmi', 'N/A')}")
        print(f"Report Type         : {s.get('report_type', 'N/A').upper()}")
        print(f"Confirmed Abnormals : {s.get('confirmed_abnormals', [])}")
        print(f"Summary             : {resp.get('summary', '')}")
        
        abnormals = resp.get("abnormal_findings", [])
        if abnormals:
            print("Abnormal Findings   :")
            for ab in abnormals:
                print(f"  - {ab.get('marker')}: {ab.get('status')} ({ab.get('explanation')})")
        else:
            print("Abnormal Findings   : None")
            
        print(f"Health Implications : {', '.join(resp.get('health_implications', []))}")
        print(f"Foods to Eat        : {', '.join(resp.get('foods_to_eat', []))}")
        print(f"Foods to Avoid      : {', '.join(resp.get('foods_to_avoid', []))}")
        print(f"Exercise            : {', '.join(resp.get('exercise', []))}")
        
        questions = resp.get("doctor_questions", [])
        if questions:
            print("Suggested Questions for Doctor:")
            for q in questions:
                print(f"  - {q}")
                
    print("\n" + "=" * 60)

if __name__ == "__main__":
    # Filter out Jupyter/IPython notebook flags/args (like -f and kernel JSON paths)
    path = "medical_dataset.json"
    if len(sys.argv) > 1:
        valid_args = [arg for arg in sys.argv[1:] if not arg.startswith('-') and 'jupyter' not in arg.lower() and 'ipykernel' not in arg.lower()]
        if valid_args:
            path = valid_args[0]
            
    print_random_samples(path)