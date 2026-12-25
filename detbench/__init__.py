"""Object detection benchmark with one data loader, one metric and one protocol for every framework."""
import os

# Nothing about a dataset or a run leaves the machine; only pretrained weights are downloaded.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
