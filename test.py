import os

from csiio import CSIDataFile

setup_id = "BKLI_GILL_LI7200"
folder = f"/media/projects/z/spirro00/{setup_id}/TOB3/"
files = [folder + file for file in os.listdir(folder)]
reader = CSIDataFile(files[:3])
data = reader.read()
# reader.paths = []
QUIET = True
outfiles = reader.write(
    folder.replace("TOB3", "TOB1") + setup_id,
    quiet=QUIET,
    output_format="TOB1",
    split_window="30Min",
    max_workers=3,
    columns=[
        "U (m/s)",
        "V (m/s)",
        "W (m/s)",
        "T_SONIC (K)",
        "LI_CO2 (mmol/m3)",
        "LI_H2O (mmol/m3)",
        "LI_cell_press (kPa)",
        "LI_diag (arb)",
    ],
)
print(outfiles)
