"""pytest finds the plugin in the tree; a vLLM env that installed it runs the tests with unittest."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
