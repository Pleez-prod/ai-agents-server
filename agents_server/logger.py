"""Logger module."""

import os

from pleez_cloud_logger import CustomLogger

logger = CustomLogger(os.getenv("K_SERVICE", "agents-server"))
