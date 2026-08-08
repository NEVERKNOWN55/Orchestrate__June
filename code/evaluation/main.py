import pandas as pd

print("🔍 Running Validation Check...")

# 1. Load the ground truth samples and your generated output
sample_df = pd.read_csv("dataset/sample_claims.csv")
output_df = pd.read_csv("output.csv")

# 2. Merge on user_id to compare only the sample rows
eval_df = pd.merge(
    sample_df[['user_id', 'claim_status', 'issue_type', 'object_part']], 
    output_df[['user_id', 'claim_status', 'issue_type', 'object_part']], 
    on='user_id', 
    suffixes=('_expected', '_predicted')
)

# 3. Calculate accuracy metrics
total = len(eval_df)
if total == 0:
    print("⚠️ No matching user_ids found between sample_claims.csv and your output.csv.")
else:
    status_correct = (eval_df['claim_status_expected'] == eval_df['claim_status_predicted']).sum()
    issue_correct = (eval_df['issue_type_expected'] == eval_df['issue_type_predicted']).sum()
    part_correct = (eval_df['object_part_expected'] == eval_df['object_part_predicted']).sum()

    print(f"\n📈 Results on {total} Sample Claims:")
    print(f"✅ Claim Status Match: {status_correct}/{total} ({(status_correct/total)*100:.1f}%)")
    print(f"✅ Issue Type Match:   {issue_correct}/{total} ({(issue_correct/total)*100:.1f}%)")
    print(f"✅ Object Part Match:  {part_correct}/{total} ({(part_correct/total)*100:.1f}%)")