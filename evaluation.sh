#!/bin/bash
echo "=========================================="
echo "LHD Evaluation"
echo "=========================================="

# Output directory
OUTPUT_DIR="evaluation_results"

# Configuration
OBSTACLE_VARIATIONS=12
POSITION_VARIATIONS=10

DEVICE="cuda"
SEED=42
VISUALIZE_ENABLE="true"
DO_PRINT="false"

# Maps to evaluate
MAPS=("drop" "conveyor" "shelf" "room") 
GOAL_CONFIGS=(3 6 9)

# If you want to test on "ood" map, set MAPS and GOAL_CONFIGS accordingly
# MAPS=("ood")
# GOAL_CONFIGS=(3 6 9)
# OBSTACLE_VARIATIONS=1
# POSITION_VARIATIONS=50

# Total progress
TOTAL_CONFIGS=$((${#MAPS[@]} * ${#GOAL_CONFIGS[@]}))
CURRENT_CONFIG=0

echo ""
echo "Starting evaluations..."
echo "Obstacle variations: $OBSTACLE_VARIATIONS"
echo "Position variations: $POSITION_VARIATIONS"
echo ""

# Loop through all configurations
for MAP in "${MAPS[@]}"; do
    for NUM_GOALS in "${GOAL_CONFIGS[@]}"; do
        CURRENT_CONFIG=$((CURRENT_CONFIG + 1))
        
        echo ""
        echo "=========================================="
        echo "Configuration $CURRENT_CONFIG of $TOTAL_CONFIGS"
        echo "Map: $MAP | Goals: $NUM_GOALS"
        echo "=========================================="
        
        # Run evaluation
        python evaluation.py \
            --map $MAP \
            --num_goals $NUM_GOALS \
            --device $DEVICE \
            --output_dir $OUTPUT_DIR \
            --obstacle_variations $OBSTACLE_VARIATIONS \
            --position_variations $POSITION_VARIATIONS \
            --seed $SEED \
            --visualize $VISUALIZE_ENABLE \
            --do_print $DO_PRINT
        # Check if evaluation was successful
        if [ $? -eq 0 ]; then
            echo "✓ Completed: $MAP - ${NUM_GOALS} goals"
        else
            echo "✗ Failed: $MAP - ${NUM_GOALS} goals"
            echo "Continuing with next configuration..."
        fi
    done
done

echo ""
echo "=========================================="
echo "All evaluations completed!"
echo "=========================================="

# Generate combined summary
python - <<EOF
import pandas as pd
import json
from pathlib import Path

output_dir = Path("$OUTPUT_DIR")
maps = ["drop", "conveyor", "shelf", "room", "ood"]
goal_configs = [3, 6, 9]

all_results = []
summaries = []

for map_name in maps:
    for num_goals in goal_configs:
        csv_file = output_dir / f"{map_name}_{num_goals}goal_results.csv"
        json_file = output_dir / f"{map_name}_{num_goals}goal_summary.json"
        
        if csv_file.exists():
            df = pd.read_csv(csv_file)
            all_results.append(df)
            
        if json_file.exists():
            with open(json_file, 'r') as f:
                summary = json.load(f)
                summaries.append(summary)

# Create summary table
if summaries:
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(output_dir / "summary_table.csv", index=False)
    
    print("\n" + "="*70)
    print("OVERALL SUMMARY")
    print("="*70)
    print(summary_df.to_string(index=False))
    print("="*70)
    
    # Calculate overall statistics
    total_runs = summary_df['total_runs'].sum()
    overall_success = (summary_df['success_rate'] * summary_df['total_runs']).sum() / total_runs
    
    print(f"\nTotal Evaluations: {total_runs}")
    print(f"Overall Success Rate: {overall_success:.2%}")
    print(f"\nResults saved to: {output_dir}")
    print("="*70)
EOF

echo ""
echo "Done!"
