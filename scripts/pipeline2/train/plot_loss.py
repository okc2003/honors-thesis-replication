#!/usr/bin/env python3
import json, sys
from pathlib import Path
import matplotlib.pyplot as plt

root = Path("runs")
runs = sorted(root.glob("*-ft-mistral7b*"), key=lambda p: p.stat().st_mtime, reverse=True)
if not runs:
    sys.exit("No fine-tune runs found in ./runs")
rundir = runs[0]
state = json.load(open(rundir/"trainer_state.json","r"))

# Collect training loss over time
steps, losses = [], []
for log in state.get("log_history", []):
    if "loss" in log and "step" in log:
        steps.append(log["step"])
        losses.append(log["loss"])

if not steps:
    sys.exit("No training loss entries found in trainer_state.json")

plt.figure()
plt.plot(steps, losses, marker='o')
plt.xlabel("Step")
plt.ylabel("Training loss")
plt.title(f"Training loss — {rundir.name}")
plt.grid(True, linestyle=':')
out = rundir/"loss.png"
plt.savefig(out, bbox_inches='tight', dpi=160)
print(f"Wrote {out}")
