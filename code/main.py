from PIL import Image
import io
import os
import pandas as pd
import json
import base64
import time
from openai import OpenAI

# Initialize client using Groq (OpenAI-compatible)
# Or swap with any vision endpoint you have access to
client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ.get("GROQ_API_KEY")
)

MODEL_NAME = "meta-llama/llama-4-scout-17b-16e-instruct"

# Load Datasets
print("📂 Loading datasets...")
claims_df = pd.read_csv("dataset/claims.csv")
history_df = pd.read_csv("dataset/user_history.csv").set_index("user_id")
requirements_df = pd.read_csv("dataset/evidence_requirements.csv")

def encode_image(image_path):
    """Resizes, standardizes to RGB, and encodes image to base64."""
    try:
        with Image.open(image_path) as img:
            # 1. Convert to standard RGB (fixes 'invalid image data' alpha channel errors)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # 2. Resize while maintaining aspect ratio (fixes 'Entity Too Large' errors)
            # 1024x1024 is plenty of resolution for the LLM to spot damage
            img.thumbnail((768, 768))
            
            # 3. Compress and encode
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=85)
            return base64.b64encode(buffer.getvalue()).decode('utf-8')
    except Exception as e:
        print(f"⚠️ Error processing image {image_path}: {e}")
        return None

def analyze_claim(row):
    user_id = row['user_id']
    image_paths_str = row['image_paths']
    user_claim = row['user_claim']
    claim_object = row['claim_object']
    
    # 1. Gather User History Context
    user_history_context = "No history found."
    if user_id in history_df.index:
        hist = history_df.loc[user_id]
        user_history_context = f"Past Claims: {hist['past_claim_count']}, Rejected: {hist['rejected_claim']}, Flags: {hist['history_flags']}, Summary: {hist['history_summary']}"
        
    # 2. Gather Evidence Requirements
    reqs = requirements_df[requirements_df['claim_object'].isin([claim_object, 'all'])]
    reqs_context = reqs.to_string(index=False)

    # 3. Process Images
    image_paths = image_paths_str.split(';')
    image_contents = []
    
    # Text instruction component
    prompt_text = f"""
    You are an expert multi-modal fraud detection and damage validation engine.
    Analyze the following claim and images to verify if the evidence supports the user's claim.
    
    === CLAIM CONTEXT ===
    User ID: {user_id}
    Object Category: {claim_object}
    User Claim Statement: "{user_claim}"
    
    === MINIMUM EVIDENCE REQUIREMENTS ===
    {reqs_context}
    
    === USER RISK HISTORY ===
    {user_history_context}
    
   === INSTRUCTIONS ===
    Provide your evaluation strictly as a valid JSON object matching the exact keys below.
    Ensure values exactly match the allowed parameters. If multiple parts or flags apply, separate them with a semicolon (;).

    Allowed values:
    - claim_status: supported, contradicted, not_enough_information
    - issue_type: dent, scratch, crack, glass_shatter, broken_part, missing_part, torn_packaging, crushed_packaging, water_damage, stain, none, unknown
    - object_part (for car): front_bumper, rear_bumper, door, hood, windshield, side_mirror, headlight, taillight, fender, quarter_panel, body, unknown
    - object_part (for laptop): screen, keyboard, trackpad, hinge, lid, corner, port, base, body, unknown
    - object_part (for package): box, package_corner, package_side, seal, label, contents, item, unknown
    
    Respond ONLY with a JSON object format:
    {{
      "chain_of_thought": "Analyze the image closely step-by-step. What object is it? What part is damaged? Does it match the user claim? Think critically before classifying.",
      "evidence_standard_met": true/false,
      "evidence_standard_met_reason": "Concise reason why requirements were or weren't met",
      "risk_flags": "flag1;flag2 or none",
      "issue_type": "enum_value",
      "object_part": "enum_value1;enum_value2",
      "claim_status": "enum_value",
      "claim_status_justification": "Concise explanation grounded in specific images",
      "supporting_image_ids": "semicolon_separated_image_filenames_without_extensions_or_none",
      "valid_image": true/false,
      "severity": "enum_value"
    }}
    """

    content_list = [{"type": "text", "text": prompt_text}]
    
    # Attach each image to the payload
    # Attach each image to the payload
    for path in image_paths:
        path = path.strip()
        # Add the 'dataset/' prefix to the path
        full_path = os.path.join("dataset", path) 
        b64_img = encode_image(full_path)
        if b64_img:
            content_list.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{b64_img}"
                }
            })

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": content_list}],
            response_format={"type": "json_object"},
            temperature=0.0
        )
        
        result_json = json.loads(response.choices[0].message.content)
        return result_json
    except Exception as e:
        print(f"❌ Error processing row for user {user_id}: {e}")
        # Fallback values to maintain system stability
        return {
            "evidence_standard_met": False,
            "evidence_standard_met_reason": "API_ERROR",
            "risk_flags": "manual_review_required",
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": f"Execution error: {str(e)}",
            "supporting_image_ids": "none",
            "valid_image": False,
            "severity": "unknown"
        }

# 4. Loop over claims and generate outputs
output_rows = []

print(f"🚀 Processing {len(claims_df)} claims...")
for index, row in claims_df.iterrows():
    print(f"Processing row {index + 1}/{len(claims_df)} (User: {row['user_id']})")
    
    analysis = analyze_claim(row)
    
    # Format according to exact output schema requirements
    output_record = {
        "user_id": row['user_id'],
        "image_paths": row['image_paths'],
        "user_claim": row['user_claim'],
        "claim_object": row['claim_object'],
        "evidence_standard_met": str(analysis.get("evidence_standard_met", False)).lower(),
        "evidence_standard_met_reason": analysis.get("evidence_standard_met_reason", "none"),
        "risk_flags": analysis.get("risk_flags", "none"),
        "issue_type": analysis.get("issue_type", "unknown"),
        "object_part": analysis.get("object_part", "unknown"),
        "claim_status": analysis.get("claim_status", "not_enough_information"),
        "claim_status_justification": analysis.get("claim_status_justification", "No justification provided."),
        "supporting_image_ids": analysis.get("supporting_image_ids", "none"),
        "valid_image": str(analysis.get("valid_image", False)).lower(),
        "severity": analysis.get("severity", "unknown")
    }
    output_rows.append(output_record)
    time.sleep(0.5) # Gentle rate-limiting safety window

# Save final predictions
output_df = pd.DataFrame(output_rows)
output_df.to_csv("output.csv", index=False)
print("✅ Evaluation complete! output.csv written successfully.")