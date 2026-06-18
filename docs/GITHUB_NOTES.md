# Repository Notes

## Project Layout

```text
.
|-- app.py                     # GUI inference entry point
|-- collector.py               # GUI data collection entry point
|-- run_app.bat                # Windows app launcher
|-- run_collector.bat          # Windows collector launcher
|-- configs/
|   |-- train.toml             # Versioned training configuration
|   `-- label_rules.toml       # Extensible app/domain labeling rules
|-- scripts/
|   |-- prepare_dataset.py     # Optional preprocessing utility
|   `-- train.py               # Optional training utility
|-- models/
|   `-- best_model.pt          # Bundled inference checkpoint
|-- docs/
|   |-- GITHUB_NOTES.md
|   `-- MODEL_CARD.md
|-- README.md
`-- requirements.txt
```

The application and collector are the public entry points. Dataset preparation and training are optional developer workflows and live under `scripts/`.

Local screenshots, processed datasets, logs, virtual environments, and experiment runs are excluded through `.gitignore`.
