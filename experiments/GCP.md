# Final runs on a GCP VM

`final_runs.py` does what `train_and_eval_colab.ipynb` does, on a VM with several GPUs: GPU 0 trains while the other GPUs run the official evaluation. Every command saves its work under `~/cis6280-final/` and skips what is already done, so after a crash or disconnect you run the same command again.

## 0. The VM
- **GPUs:** 4 × T4 (anything works; GPU 0 trains, the rest evaluate).
- **CPU cores matter most:** evaluation is physics simulation on CPU cores, one worker per core. With 4 T4s, an N1 machine can have up to 96 vCPUs; take as many as your quota allows (at least `n1-standard-32`).
- **RAM:** training holds ~25 GB of data; each evaluation worker needs ~2–3 GB. `n1-standard-32` (120 GB) is fine.
- **Disk:** at least 100 GB.
- **Image:** one with NVIDIA drivers (e.g. a Deep Learning VM image).

## 1. Connect
From Cloud Shell (console.cloud.google.com → the `>_` icon, top right), or any machine with the gcloud CLI:
```
gcloud compute ssh cis6280-team-07 --project=cis6280-seas-2213 --zone=us-east4-b --tunnel-through-iap
```

## 2. Copy our current policy to the VM
In Cloud Shell: ⋮ menu → **Upload** → `policy.pt` (from Modal: `modal volume get cis6280-data runs/df-c2-state-s0.04-20k/policy.pt .\policy.pt`). Then, still in Cloud Shell:
```
gcloud compute scp policy.pt cis6280-team-07:~/policy.pt --project=cis6280-seas-2213 --zone=us-east4-b --tunnel-through-iap
```

## 3. Code and setup (on the VM)
```
git clone https://github.com/amitr24/cis6280-block-stacking.git   # private: username + a GitHub token as the password
cd cis6280-block-stacking
bash experiments/gcp_setup.sh                 # packages, .venv, GPU + rendering check (~10 min)
. .venv/bin/activate
python experiments/final_runs.py setup --policy ~/policy.pt   # weights, subgoals, 13 GB training data
python experiments/final_runs.py bench        # training speed -> how many steps fit in your time
```

## 4. Run (inside tmux, so it survives disconnects)
```
tmux new -s train
. .venv/bin/activate
python experiments/final_runs.py sigma          # ~30 min; picks low-noise vs all demonstrations
python experiments/final_runs.py train --steps <from bench>
```
Detach with `Ctrl-b d`. Then the safety-net official run, in a second window:
```
tmux new -s eval
. .venv/bin/activate
python experiments/final_runs.py safety         # official run 1 (current policy) + run 2 (baseline, compute check)
```
Any time: `python experiments/final_runs.py status` (training progress, curves in `~/cis6280-final/results/training_curves.png`, official runs so far). Reattach with `tmux attach -t train` / `tmux attach -t eval`.

## 5. After training finishes
```
python experiments/final_runs.py pick           # long-trained vs current, 100 scenes, planner on
python experiments/final_runs.py final          # Experiment A run, + new official run if the new policy won
python experiments/final_runs.py summary        # table, compute ratio, paired comparisons, points
```

## 6. Keep the results with the code
The reports must be submitted with the code:
```
mkdir -p results/official && cp -r ~/cis6280-final/results/official/* results/official/
cp ~/cis6280-final/results/summary.* ~/cis6280-final/results/training_curves.png results/
git add results && git commit -m "Official evaluation reports" && git push
```
Stop the VM when you're done; a running VM with GPUs keeps using credits.
