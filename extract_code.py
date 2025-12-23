import json

with open("e:/machine learning project/machine_learning_project.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

with open("e:/machine learning project/notebook_code.py", "w", encoding="utf-8") as out:
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            out.write("".join(cell["source"]))
            out.write("\n\n# -- CELL BOUNDARY -- \n\n")
