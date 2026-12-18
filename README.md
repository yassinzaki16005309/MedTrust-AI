# MedTrust AI

Research prototype studying calibration, uncertainty estimation and selective prediction
for chest X-ray classification (NIH ChestX-ray14: Effusion, Atelectasis, Cardiomegaly).

**Not a clinically validated diagnostic system.**

Setup (PowerShell, from the repo root):

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python scripts\make_splits.py
    python -m pytest -q

See `docs/decisions.md` for the decision log and `data/README.md` for data instructions.
