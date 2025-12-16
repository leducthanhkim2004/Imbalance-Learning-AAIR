import matplotlib.pyplot as plt
import os
import re
import pandas as pd
import seaborn as sns

# --- CONFIG ---
SEARCH_DIR = "imbalanced-DL-sampling/kim/results"  # Directory to search for logs
OUTPUT_DIR = "results/compare" # Where to save the plots

def find_all_log_files(start_dir):
    """Recursively finds all .log files starting with 'train_'."""
    log_files = []
    for root, dirs, files in os.walk(start_dir):
        for file in files:
            if file.endswith(".log") and file.startswith("train_"):
                log_files.append(os.path.join(root, file))
    return log_files

def analyze_log_content(filepath):
    """Parses a single log file to extract experiment config and best accuracy."""
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    # 1. Parse Header from filename (Robust fallback)
    # Filename format: train_dataset_aug_ratio.log
    filename = os.path.basename(filepath).replace(".log", "")
    parts = filename.split('_')
    
    if len(parts) < 4:
        return None

    # Logic: 
    # - Last part is Ratio (e.g. "Baseline" or "r0.7")
    # - Second to last is Augmentation ("trivial" or "weak")
    # - Everything between 'train' and 'aug' is the Dataset name
    ratio_str = parts[-1]
    aug_raw = parts[-2]
    dataset_raw = "_".join(parts[1:-2]) # Rejoin dataset parts (e.g. "imbalance_cifar10")

    # 2. Format Dataset Name for Plotting
    is_imbalanced = "imbalance" in dataset_raw.lower()
    is_c100 = "cifar100" in dataset_raw.lower()
    
    if is_c100:
        base_name = "CIFAR-100"
    else:
        base_name = "CIFAR-10"
        
    if is_imbalanced:
        dataset = f"{base_name} (Imbalanced)"
    else:
        dataset = f"{base_name} (Balanced)"

    # 3. Determine Method & Ratio
    if "Baseline" in ratio_str or "None" in ratio_str:
        method = "Baseline"
        ratio = 1.0
    else:
        try:
            ratio = float(ratio_str.replace("r", ""))
        except ValueError:
            return None 

        if "Calculating CLIP Consistency Scores" in content:
            method = "Dynamic (Ours)"
        elif "Random" in content:
            method = "Random"
        else:
            method = "Dynamic (Ours)"

    # 4. Extract Best Validation Accuracy using Regex
    # Matches: "ValLoss: 0.3013 Acc: 92.00%" -> captures 92.00
    val_acc_pattern = re.findall(r"ValLoss:.*?Acc:\s*([\d\.]+)", content)
    
    if not val_acc_pattern:
        return None
        
    best_acc = max([float(x) for x in val_acc_pattern])

    return {
        "Dataset": dataset,
        "Augmentation": aug_raw,
        "Method": method,
        "Ratio": ratio,
        "Accuracy": best_acc
    }

def main():
    print(f"🔍 Scanning directory: {os.path.abspath(SEARCH_DIR)}")
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
    all_logs = find_all_log_files(SEARCH_DIR)
    
    if not all_logs:
        print("❌ No .log files found.")
        return

    print(f"📂 Found {len(all_logs)} log files. Parsing...")
    
    data = []
    for log in all_logs:
        result = analyze_log_content(log)
        if result:
            data.append(result)
            print(f"  -> Parsed: {result['Dataset']} | {result['Method']} r{result['Ratio']} | Acc: {result['Accuracy']}%")

    if not data:
        print("❌ Could not extract valid data.")
        return

    df = pd.DataFrame(data)
    
    # --- PLOTTING ---
    sns.set_style("whitegrid")
    
    datasets = df["Dataset"].unique()
    augs = df["Augmentation"].unique()

    for d in datasets:
        for a in augs:
            subset = df[(df["Dataset"] == d) & (df["Augmentation"] == a)]
            
            if subset.empty:
                continue

            plt.figure(figsize=(10, 6))
            
            # 1. Plot Baseline Line
            baseline_row = subset[subset["Method"] == "Baseline"]
            if not baseline_row.empty:
                val = baseline_row["Accuracy"].max()
                plt.axhline(y=val, color='black', linestyle='--', label=f'Baseline (100% Data): {val:.2f}%')
            
            # 2. Plot Dynamic/Random Lines
            plot_data = subset[subset["Method"] != "Baseline"]
            
            if not plot_data.empty:
                plot_data = plot_data.sort_values("Ratio")
                
                # Draw the line plot
                ax = sns.lineplot(
                    data=plot_data, 
                    x="Ratio", 
                    y="Accuracy", 
                    hue="Method", 
                    style="Method",
                    markers=True, 
                    dashes=False, 
                    linewidth=2.5, 
                    markersize=10
                )

                # ADD TEXT LABELS FOR ACCURACY
                for line in range(0, plot_data.shape[0]):
                     p = plot_data.iloc[line]
                     plt.text(p.Ratio, p.Accuracy + 0.1, f"{p.Accuracy:.2f}%", 
                              horizontalalignment='center', size='medium', color='black', weight='semibold')

            plt.title(f"Data Efficiency: {d} ({a} Aug)", fontsize=14, fontweight='bold')
            plt.ylabel("Test Accuracy (%)", fontsize=12)
            plt.xlabel("Data Retention Ratio", fontsize=12)
            
            # Auto-scale Y axis
            if not subset.empty:
                y_min = subset["Accuracy"].min() - 1.0
                y_max = subset["Accuracy"].max() + 1.0
                plt.ylim(bottom=y_min, top=y_max)
            
            safe_d = d.replace(" ", "_").replace("(", "").replace(")", "")
            filename = f"Efficiency_{safe_d}_{a}.png"
            save_path = os.path.join(OUTPUT_DIR, filename)
            
            plt.legend(title="Selection Method")
            plt.tight_layout()
            plt.savefig(save_path, dpi=300)
            print(f"🖼️  Saved plot: {save_path}")
            plt.close()

    print(f"\n✅ Done! Check the '{OUTPUT_DIR}' folder.")

if __name__ == "__main__":
    main()