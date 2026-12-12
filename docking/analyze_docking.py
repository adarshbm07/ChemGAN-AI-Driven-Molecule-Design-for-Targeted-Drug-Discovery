import os
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# CHEMGAN DOCKING ANALYSIS PIPELINE
# =========================================================
#
# PURPOSE:
#
# ✅ Analyze AutoDock Vina results
# ✅ Rank fungicide candidates
# ✅ Compute docking statistics
# ✅ Save top hits
# ✅ Visualize docking distribution
#
# =========================================================
#
# TARGET:
# Scytalone Dehydratase
# PDB ID: 1STD
# Organism: Magnaporthe oryzae
#
# =========================================================

# =========================================================
# PATH CONFIGURATION
# =========================================================

RESULTS_CSV = (
    r"docking/docking_results.csv"
)

TOP_HITS_CSV = (
    r"data/processed/top_hits.csv"
)

OUTPUT_DIR = (
    r"docking/outputs"
)

PLOT_PATH = os.path.join(
    OUTPUT_DIR,
    "docking_score_distribution.png"
)

# Create output folder safely
os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# =========================================================
# VALIDATION
# =========================================================

if not os.path.exists(RESULTS_CSV):

    raise FileNotFoundError(
        f"\nMissing docking results:\n"
        f"{RESULTS_CSV}"
    )

# =========================================================
# LOAD RESULTS
# =========================================================

print("\nLoading docking results...\n")

df = pd.read_csv(RESULTS_CSV)

# =========================================================
# VALIDATE CONTENT
# =========================================================

if len(df) == 0:

    raise ValueError(
        "\nNo docking results found."
    )

# =========================================================
# SORT RESULTS
# =========================================================
#
# More negative affinity = stronger binding
#
# Example:
# -8.5 better than -5.2
#
# =========================================================

df = df.sort_values(
    by="Binding_Affinity"
)

# =========================================================
# SAVE TOP HITS
# =========================================================

TOP_N = 10

top_hits = df.head(TOP_N)

top_hits.to_csv(
    TOP_HITS_CSV,
    index=False
)

# =========================================================
# COMPUTE STATISTICS
# =========================================================

avg_affinity = df[
    "Binding_Affinity"
].mean()

best_affinity = df[
    "Binding_Affinity"
].min()

worst_affinity = df[
    "Binding_Affinity"
].max()

std_affinity = df[
    "Binding_Affinity"
].std()

# =========================================================
# REPORT
# =========================================================

print("===================================")
print("DOCKING ANALYSIS REPORT")
print("===================================\n")

print(
    f"Total Docked Ligands : {len(df)}"
)

print(
    f"\nAverage Affinity : "
    f"{avg_affinity:.3f} kcal/mol"
)

print(
    f"Best Affinity    : "
    f"{best_affinity:.3f} kcal/mol"
)

print(
    f"Worst Affinity   : "
    f"{worst_affinity:.3f} kcal/mol"
)

print(
    f"Std Deviation    : "
    f"{std_affinity:.3f}"
)

# =========================================================
# INTERPRETATION
# =========================================================

print("\n===================================")
print("SCIENTIFIC INTERPRETATION")
print("===================================\n")

if best_affinity < -9:

    interpretation = (
        "Exceptional binding candidates"
    )

elif best_affinity < -7:

    interpretation = (
        "Strong docking candidates"
    )

elif best_affinity < -6:

    interpretation = (
        "Promising preliminary hits"
    )

elif best_affinity < -5:

    interpretation = (
        "Moderate binding molecules"
    )

else:

    interpretation = (
        "Weak docking candidates"
    )

print(
    f"Docking Quality : {interpretation}"
)

# =========================================================
# PRINT TOP HITS
# =========================================================

print("\n===================================")
print("TOP FUNGICIDE CANDIDATES")
print("===================================\n")

print(top_hits)

# =========================================================
# VISUALIZATION
# =========================================================
#
# Distribution of docking affinities
#
# More negative = better
#
# =========================================================

plt.figure(figsize=(10, 6))

plt.hist(

    df["Binding_Affinity"],

    bins=10
)

plt.xlabel(
    "Binding Affinity (kcal/mol)"
)

plt.ylabel(
    "Number of Molecules"
)

plt.title(
    "AutoDock Vina Affinity Distribution"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    PLOT_PATH,
    dpi=300
)

# =========================================================
# SAVE SUMMARY
# =========================================================

summary_path = os.path.join(
    OUTPUT_DIR,
    "docking_summary.txt"
)

with open(summary_path, "w") as f:

    f.write(
        "CHEMGAN DOCKING ANALYSIS REPORT\n"
    )

    f.write(
        "===================================\n\n"
    )

    f.write(
        f"Total Docked Ligands : {len(df)}\n"
    )

    f.write(
        f"Average Affinity     : "
        f"{avg_affinity:.3f} kcal/mol\n"
    )

    f.write(
        f"Best Affinity        : "
        f"{best_affinity:.3f} kcal/mol\n"
    )

    f.write(
        f"Worst Affinity       : "
        f"{worst_affinity:.3f} kcal/mol\n"
    )

    f.write(
        f"Std Deviation        : "
        f"{std_affinity:.3f}\n"
    )

    f.write(
        f"\nDocking Quality      : "
        f"{interpretation}\n"
    )

# =========================================================
# FINAL OUTPUT
# =========================================================

print("\n===================================")
print("ANALYSIS COMPLETED")
print("===================================\n")

print(
    f"Top hits saved to:\n"
    f"{TOP_HITS_CSV}"
)

print(
    f"\nDistribution plot saved to:\n"
    f"{PLOT_PATH}"
)

print(
    f"\nSummary report saved to:\n"
    f"{summary_path}"
)

# =========================================================
# SCIENTIFIC NOTES
# =========================================================
#
# Binding Affinity Interpretation:
#
# > -5 kcal/mol
# Weak binding
#
# -5 to -6 kcal/mol
# Moderate binding
#
# -6 to -7 kcal/mol
# Promising preliminary hits
#
# -7 to -9 kcal/mol
# Strong inhibitors
#
# < -9 kcal/mol
# Exceptional binders
#
# =========================================================
#
# IMPORTANT:
#
# Docking scores alone do NOT prove
# biological activity.
#
# Further steps:
#
# ✅ Molecular dynamics
# ✅ ADMET prediction
# ✅ QSAR modeling
# ✅ Experimental validation
#
# are required.
#
# =========================================================