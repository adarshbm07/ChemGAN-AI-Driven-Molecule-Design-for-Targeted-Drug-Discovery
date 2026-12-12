import os
import subprocess
import pandas as pd

from tqdm import tqdm

# =========================================================
# REAL AUTODOCK VINA DOCKING PIPELINE
# =========================================================
#
# ChemGAN Agrochemical Discovery
#
# Target:
# Scytalone Dehydratase
# PDB ID: 1STD
# Organism: Magnaporthe oryzae
#
# =========================================================
# THIS VERSION:
#
# ✅ Uses REAL AutoDock Vina
# ✅ Uses REAL receptor PDBQT
# ✅ Converts ligands automatically
# ✅ Extracts REAL binding affinities
# ✅ Saves docking logs
# ✅ Handles failures safely
# ✅ Windows compatible
# ✅ RTX 3050 safe
# ✅ CPU-safe docking configuration
#
# =========================================================

# =========================================================
# PATH CONFIGURATION
# =========================================================

# AutoDock Vina executable
VINA_EXE = r"E:\ChemGAN_Drug_Discovery\vina\vina.exe"

# Open Babel executable
OBABEL_EXE = r"E:\OpenBabel-3.1.1\obabel.exe"

# Prepared receptor PDBQT
RECEPTOR_PDBQT = (
    r"docking/receptor/1std.pdbqt"
)

# Ligand directory
LIGAND_DIR = (
    "docking/pharmacophore_ligands"
)

# Docking output directory
OUTPUT_DIR = (
    "docking/pharmacophore_outputs"
)

# Final CSV results
RESULTS_CSV = (
    "docking/pharmacophore_docking_results.csv"
)
# Create output directory safely
os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# =========================================================
# DOCKING BOX CONFIGURATION
# =========================================================
#
# Approximate active-site region
# for 1STD (Scytalone Dehydratase)
#
# These values are reasonable starter values.
#
# =========================================================

CENTER_X = 16
CENTER_Y = 24
CENTER_Z = 9

SIZE_X = 20
SIZE_Y = 20
SIZE_Z = 20

# =========================================================
# VINA SETTINGS
# =========================================================

# Higher exhaustiveness = slower but better search
EXHAUSTIVENESS = 32

# Number of docking poses
NUM_MODES = 20

# CPU threads
# RTX GPU does NOT affect docking
CPU_THREADS = 8

# =========================================================
# VALIDATION
# =========================================================

if not os.path.exists(VINA_EXE):

    raise FileNotFoundError(
        f"\nMissing Vina executable:\n{VINA_EXE}"
    )

if not os.path.exists(OBABEL_EXE):

    raise FileNotFoundError(
        f"\nMissing Open Babel executable:\n{OBABEL_EXE}"
    )

if not os.path.exists(RECEPTOR_PDBQT):

    raise FileNotFoundError(
        f"\nMissing receptor PDBQT:\n"
        f"{RECEPTOR_PDBQT}"
    )

# =========================================================
# LOAD LIGANDS
# =========================================================

ligands = [

    f for f in os.listdir(LIGAND_DIR)

    if f.endswith(".pdb")
]

print("\n===================================")
print("REAL AUTODOCK VINA DOCKING")
print("===================================\n")

print(
    f"Found {len(ligands)} ligands."
)

print(
    "\nUsing prepared receptor PDBQT."
)

# =========================================================
# RESULTS STORAGE
# =========================================================

results = []

successful = 0

failed = 0

# =========================================================
# DOCKING LOOP
# =========================================================

print("\nRunning docking...\n")

for ligand_file in tqdm(ligands):

    try:

        # =================================================
        # FILE PATHS
        # =================================================

        ligand_pdb = os.path.join(
            LIGAND_DIR,
            ligand_file
        )

        ligand_pdbqt = ligand_pdb.replace(
            ".pdb",
            ".pdbqt"
        )

        output_pdbqt = os.path.join(

            OUTPUT_DIR,

            ligand_file.replace(
                ".pdb",
                "_docked.pdbqt"
            )
        )

        log_file = os.path.join(

            OUTPUT_DIR,

            ligand_file.replace(
                ".pdb",
                ".txt"
            )
        )

        # =================================================
        # CONVERT LIGAND TO PDBQT
        # =================================================
        #
        # IMPORTANT:
        # Ligands SHOULD contain:
        # ROOT / BRANCH / TORSDOF
        #
        # because ligands are flexible.
        #
        # =================================================

        ligand_convert_command = [

            OBABEL_EXE,

            ligand_pdb,

            "-O",

            ligand_pdbqt
        ]

        ligand_convert = subprocess.run(

            ligand_convert_command,

            capture_output=True,

            text=True
        )

        # =================================================
        # VERIFY PDBQT CREATION
        # =================================================

        if not os.path.exists(ligand_pdbqt):

            failed += 1

            continue

        # =================================================
        # AUTODOCK VINA COMMAND
        # =================================================

        vina_command = [

            VINA_EXE,

            "--receptor",
            RECEPTOR_PDBQT,

            "--ligand",
            ligand_pdbqt,

            "--center_x",
            str(CENTER_X),

            "--center_y",
            str(CENTER_Y),

            "--center_z",
            str(CENTER_Z),

            "--size_x",
            str(SIZE_X),

            "--size_y",
            str(SIZE_Y),

            "--size_z",
            str(SIZE_Z),

            "--exhaustiveness",
            str(EXHAUSTIVENESS),

            "--num_modes",
            str(NUM_MODES),

            "--cpu",
            str(CPU_THREADS),

            "--out",
            output_pdbqt
        ]

        # =================================================
        # RUN VINA
        # =================================================

        process = subprocess.run(

            vina_command,

            capture_output=True,

            text=True
        )

        stdout = process.stdout

        stderr = process.stderr

        # =================================================
        # SAVE DOCKING LOG
        # =================================================

        with open(log_file, "w") as f:

            f.write(stdout)

            f.write("\n")

            f.write(stderr)

        # =================================================
        # PARSE BINDING AFFINITY
        # =================================================
        #
        # Typical Vina output:
        #
        # mode | affinity | rmsd
        #
        # 1      -8.4      0.0
        #
        # =================================================

        affinity = None

        for line in stdout.splitlines():

            line = line.strip()

            if line.startswith("1 "):

                parts = line.split()

                try:

                    affinity = float(parts[1])

                    break

                except:

                    pass

        # =================================================
        # STORE RESULT
        # =================================================

        if affinity is not None:

            results.append({

                "Ligand": ligand_file,

                "Binding_Affinity": affinity
            })

            successful += 1

        else:

            failed += 1

    except Exception as e:

        failed += 1

        print(
            f"\nFailed ligand: {ligand_file}"
        )

        print(e)

# =========================================================
# SAVE RESULTS
# =========================================================

results_df = pd.DataFrame(results)

if len(results_df) > 0:

    results_df = results_df.sort_values(
        by="Binding_Affinity"
    )

results_df.to_csv(
    RESULTS_CSV,
    index=False
)

# =========================================================
# FINAL REPORT
# =========================================================

print("\n===================================")
print("DOCKING COMPLETED")
print("===================================\n")

print(f"Successful Dockings : {successful}")

print(f"Failed Dockings     : {failed}")

if len(results_df) > 0:

    print("\nTop Results:\n")

    print(results_df.head())

print(
    f"\nResults saved to:\n"
    f"{RESULTS_CSV}"
)

print(
    f"\nDocking logs saved to:\n"
    f"{OUTPUT_DIR}"
)

# =========================================================
# EXPECTED REALISTIC SCORES
# =========================================================
#
# Weak:
# > -5 kcal/mol
#
# Moderate:
# -6 to -7 kcal/mol
#
# Strong:
# -7 to -9 kcal/mol
#
# Excellent:
# < -9 kcal/mol
#
# =========================================================
#
# RTX 3050 NOTE:
#
# Docking is CPU-based.
# GPU is NOT used by AutoDock Vina.
#
# =========================================================