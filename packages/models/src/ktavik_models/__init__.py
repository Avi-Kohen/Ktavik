"""Models that read Paleo-Hebrew: their data loading, training and evaluation."""

import os

# MLflow reports its usage to its makers unless told otherwise before it is first imported.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
