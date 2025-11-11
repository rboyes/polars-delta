## Polars read/write of delta formatted tables

Pre-requisites:

- docker
- Download and install uv (https://docs.astral.sh/uv/getting-started/installation/)

To run:

- docker compose up -d (run the storage account emulator)
- uv run main.py

Warning: will download scikit-learn data and put in your home folder ~/scikit_learn_data