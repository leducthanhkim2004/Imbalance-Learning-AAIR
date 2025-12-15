import os
import re
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# CONFIGURATION
# ==========================================
INPUT_DIR = 'results'           # <--- Read logs from here
OUTPUT_DIR = 'results/compare'  # <--- Save charts into this folder


def parse_logs(input_dir):
    """
    Parses log files in the specified directory and extracts:
    Dataset, Augmentation, Ratio, and BEST VALIDATION Accuracy.
    """
    data = []

    # Matches filenames like: train_cifar10_trivial_Baseline.log or train_imbalance_cifar100_weak_r0.7.log
    filename_pattern = re.compile(r"train_(.*)_(trivial|weak)_(r[\d\.]+|Baseline)\.log")
    
    # UPDATED REGEX: Matches "ValLoss 0.3060 Acc 92.83%" format from paper_model.py
    val_acc_pattern = re.compile(r"ValLoss\s+[\d\.]+\s+Acc\s+([\d\.]+)%")

    if not os.path.exists(input_dir):
        print(f"Error: Folder '{input_dir}' does not exist.")
        return pd.DataFrame()

    log_files = glob.glob(os.path.join(input_dir, "*.log"))

    for log_file in log_files:
        basename = os.path.basename(log_file)
        match = filename_pattern.search(basename)

        if match:
            dataset_name = match.group(1)
            augmentation = match.group(2)
            ratio_str = match.group(3)

            max_val_acc = 0.0
            try:
                with open(log_file, 'r') as f:
                    for line in f:
                        # Scan for lines containing Validation results
                        if "ValLoss" in line:
                            acc_match = val_acc_pattern.search(line)
                            if acc_match:
                                acc = float(acc_match.group(1))
                                max_val_acc = max(max_val_acc, acc)
            except Exception as e:
                print(f"Error reading {log_file}: {e}")
                continue

            ratio_clean = ratio_str.replace('r', '')
            x_label = f"{augmentation}\n{ratio_clean}"

            data.append({
                'Dataset': dataset_name,
                'Augmentation': augmentation,
                'Ratio': ratio_clean,
                'Accuracy': max_val_acc,
                'X_Label': x_label
            })

    return pd.DataFrame(data)


def plot_chart(df, output_filename, chart_title):
    """
    Plots a clustered bar chart for the given DataFrame with values on top.
    """
    if df.empty:
        print(f"Skipping {output_filename}: No data found.")
        return

    # Sort to ensure consistent ordering on the X-axis
    df.sort_values(by=['Augmentation', 'Ratio'], ascending=[True, False], inplace=True)

    unique_labels = df['X_Label'].unique()
    unique_datasets = df['Dataset'].unique()

    plt.figure(figsize=(10, 6))

    x = np.arange(len(unique_labels))
    total_width = 0.6
    bar_width = total_width / len(unique_datasets)

    # Professional color palette
    colors = ['#4C72B0', '#DD8452']

    for i, dataset in enumerate(unique_datasets):
        ds_data = df[df['Dataset'] == dataset]

        heights = []
        for label in unique_labels:
            row = ds_data[ds_data['X_Label'] == label]
            heights.append(row.iloc[0]['Accuracy'] if not row.empty else 0)

        offset = (i - len(unique_datasets)/2) * bar_width + (bar_width/2)

        bars = plt.bar(x + offset, heights, bar_width, label=dataset,
                        color=colors[i % len(colors)], edgecolor='black', zorder=3)

        # Add text labels on top of bars
        for bar in bars:
            yval = bar.get_height()
            if yval > 0:
                plt.text(bar.get_x() + bar.get_width()/2,
                         yval + 0.5,
                         f'{yval:.1f}%',
                         ha='center', va='bottom',
                         fontsize=9, fontweight='bold')

    plt.title(chart_title, fontsize=14, fontweight='bold')
    plt.ylabel('Best Validation Accuracy (%)', fontsize=11)
    plt.xlabel('Augmentation & Ratio', fontsize=11)
    plt.xticks(x, unique_labels, fontsize=10)
    plt.grid(axis='y', linestyle='--', alpha=0.4, zorder=0)
    plt.legend(loc='lower right', framealpha=1.0)
    plt.ylim(0, 110)
    plt.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    plt.savefig(output_path, dpi=300)
    print(f"Generated Chart: {output_path}")
    plt.close()


if __name__ == "__main__":
    print(f"Reading logs from {INPUT_DIR}...")
    df = parse_logs(INPUT_DIR)

    if not df.empty:
        # Create separate comparison charts for each dataset type
        task_configs = [
            ("cifar10", "cifar10_balanced.png", "CIFAR-10 Balanced Performance"),
            ("imbalance_cifar10", "cifar10_imbalanced.png", "CIFAR-10 Imbalanced Performance"),
            ("cifar100", "cifar100_balanced.png", "CIFAR-100 Balanced Performance"),
            ("imbalance_cifar100", "cifar100_imbalanced.png", "CIFAR-100 Imbalanced Performance")
        ]

        for ds_key, filename, title in task_configs:
            sub_df = df[df['Dataset'] == ds_key]
            plot_chart(sub_df, filename, title)

        print("\nProcess Completed.")
    else:
        print("No matching log files found. Check your 'results' folder and filenames.")