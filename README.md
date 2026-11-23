# GDA Medical Imagery

Domain adaptation on histopathology images, using the [Camelyon17-WILDS](https://wilds.stanford.edu/datasets/#camelyon17) dataset: 96×96 tissue patches from 5 hospitals, each labelled tumor / no tumor.

We train on a labelled **source** hospital (hospital 0) and adapt to an unlabelled **target** hospital (hospital 2).

## Project layout

```
src/gda/          the project's code (import it with `from gda.data import ...`)
  data.py         dataset loading: one hospital at a time, unlabelled wrapper
  models.py       models
scripts/          scripts you run, e.g. train_source.py
notebooks/        experiments
data/             the dataset (not on GitHub, downloaded on first run)
```

## Setup

You need [Python](https://www.python.org/downloads/) 3.10 or newer, and git.

```powershell
# 1. Get the code
git clone <repo-url>
cd GDA_Medical_Imagery

# 2. Create a virtual environment and activate it
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows (PowerShell)
# source .venv/bin/activate         # macOS / Linux

# 3. Install the dependencies and the project
python -m pip install -e .
```

If PowerShell refuses to run `Activate.ps1`, run this first:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`

**GPU:** step 3 installs the CPU version of PyTorch on Windows. If you have an NVIDIA GPU, install the CUDA version first by following [pytorch.org/get-started](https://pytorch.org/get-started/locally/), then run step 3.

## Data

The dataset (~10 GB) isn't stored in this repo. It downloads automatically into `data/` the first time you run:

```powershell
python scripts/train_source.py
```

The download takes a while; after that, the data is reused. If you already have the data, put it at `data/camelyon17_v1.0/`.

## Running

```powershell
python scripts/train_source.py
```

In VS Code you can also open the file and click **▷ Run**. For notebooks, choose `.venv` as the kernel (top right of the notebook).
