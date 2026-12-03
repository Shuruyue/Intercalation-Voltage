# Notebooks

Each notebook recomputes one step of the analysis from this repository and ends with checks that fail when a
number no longer matches the published value. They are written for Google Colab (the first code cell clones
the repository and installs the pinned packages) and run from a local checkout. They have not been run on
Colab itself yet: on 2026-12-03 all six passed their checks in a fresh Python 3.12 environment with only the
setup cell's pins installed (numpy 2.5.5, torch 2.15 on the CPU). Written by `scripts/build_notebooks.py`.

| Order | Notebook | What it recomputes |
| --- | --- | --- |
| 1 | [voltage.ipynb](voltage.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuruyue/intercalation-voltage/blob/main/notebooks/voltage.ipynb) | Three energies, one number: the voltage of LiCoO2 |
| 2 | [data_cleaning.ipynb](data_cleaning.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuruyue/intercalation-voltage/blob/main/notebooks/data_cleaning.ipynb) | Where the data comes from: 5,133 to 3,430 reactions |
| 3 | [features.ipynb](features.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuruyue/intercalation-voltage/blob/main/notebooks/features.ipynb) | A material as numbers: 266 per reaction |
| 4 | [training.ipynb](training.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuruyue/intercalation-voltage/blob/main/notebooks/training.ipynb) | Inside the range, it works: 0.435 V by host, 0.399 V at random |
| 5 | [distance.ipynb](distance.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuruyue/intercalation-voltage/blob/main/notebooks/distance.ipynb) | The warning light: threshold 11.79; 92.4 % of Na and 5.0 % of Li flagged |
| 6 | [li_to_na.ipynb](li_to_na.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuruyue/intercalation-voltage/blob/main/notebooks/li_to_na.ipynb) | Lithium to sodium: 0.575 V, and a sodium shift the model gets wrong |
