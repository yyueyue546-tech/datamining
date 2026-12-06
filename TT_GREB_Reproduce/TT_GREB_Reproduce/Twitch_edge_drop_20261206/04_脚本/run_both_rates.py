"""Run both edge-drop conditions, writing results into the workspace."""
import pathlib
import sys

sys.path.insert(0, r"D:\ttgreb\code")

import run_twitch_edge40_gpu as R

OUT = pathlib.Path(r"C:\Users\yc\Documents\deepseek-harness\default-workspace\ttgreb_results\twitch")
R.RESULT_ROOT = OUT

for rate in (0.40, 0.50):
    sys.argv = [
        "run_twitch_edge40_gpu.py",
        "--device", "cuda",
        "--seeds", "2", "3", "4",
        "--edge-drop", str(rate),
    ]
    R.main()
