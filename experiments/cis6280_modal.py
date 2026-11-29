"""CIS 6280 final project on Modal: four-box stacking, training track.

Start small. The default entrypoint only runs the smoke test:

    modal run cis6280_modal.py                    # 4 scenes, one L4 GPU, released policy, < $0.75

Everything below can also run inside ONE app run, in order (training runs go in parallel):

    modal run cis6280_modal.py::pipeline --steps triage,plots
    modal run cis6280_modal.py::pipeline --steps download,train,triage,plots   # triage = the new policies

Failure triage first (scripted reference, privileged teacher, visual student on the same 50 scenes):

    modal run cis6280_modal.py::triage                 # < $0.50, writes runs/triage/*.json and runs/plots/*.png
    modal volume get cis6280-data runs/plots ./plots    # figures to your computer
    modal run cis6280_modal.py::plots                  # re-plot after any train / evaluate run

Later steps, one at a time, once the smoke test looks right. They cost more:
check the smoke run's seconds per episode before launching them on a small budget.

    modal run cis6280_modal.py::download_data     # derived caches + goals (~13 GB) into the volume
    modal run cis6280_modal.py::train --context 1 --steps 30000
    modal run cis6280_modal.py::train --context 2 --steps 30000
    modal run cis6280_modal.py::evaluate --scenes 100 --videos 10
    modal run cis6280_modal.py::watch --scenes 100035,100038          # high-res videos
    modal volume get cis6280-data runs/videos ./videos                 # download them

Everything persistent (checkpoints, dataset, runs, eval reports) lives in the
Modal Volume "cis6280-data", mounted at /data.
"""
import json
import os
import subprocess
import time
from pathlib import Path

import modal

REPO_URL = "https://github.com/GMLR-Penn/cis6280-final-project.git"
REPO_COMMIT = "9540172640099ac764e3eeca52d09265dbb018fb"
REPO = "/repo"
DATA = Path("/data")
CKPT = DATA / "checkpoints"
DATASET = DATA / "dataset"
RUNS = DATA / "runs"

MODELS_REPO = "YongYong/cis6280-stack-world-models-v2"
DATA_REPO = "YongYong/cis6280-stack-datasets-v2"
CHECKPOINTS = [
    "jepa/smwm-c3/model.pt",
    "jepa/smwm-c3/pretrain.pt",
    "policy/df-smwm-c1-sigma04/policy.pt",
    "policy/df-smwm-c1/policy.pt",
    "bc/step-050000.pt",
    "jepa/smwm-c3/onpolicy-train-log.jsonl",
]
GOALS = "goals/scripted-val300-every80/goals.npz"

# NVIDIA's EGL vendor file, so MuJoCo can render on the GPU. If the driver's EGL
# library is not present, libglvnd falls back to Mesa's software EGL (slower, still works).
NVIDIA_EGL = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libegl1", "libglvnd0", "libegl-mesa0", "libgl1-mesa-dri",
                 "libosmesa6", "libglib2.0-0")
    .run_commands(
        f"git clone {REPO_URL} {REPO} && cd {REPO} && git checkout {REPO_COMMIT}",
        "mkdir -p /usr/share/glvnd/egl_vendor.d",
        f"echo '{NVIDIA_EGL}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json",
    )
    .run_commands(f"pip install -r {REPO}/requirements-worldmodel-lock.txt",
                  f"pip install -e {REPO} --no-deps",
                  f"cd {REPO} && python scripts/fetch_assets.py")
    .env({"MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .workdir(REPO)
    # Our own analysis scripts, kept next to this file on your computer.
    .add_local_file(Path(__file__).parent / "triage.py", f"{REPO}/triage.py")
    .add_local_file(Path(__file__).parent / "plots.py", f"{REPO}/plots.py")
)
# Our changes to the repo (action-history / commanded-state policy inputs). Backward compatible:
# policies trained without the new flags load and run exactly as before.
for _rel in ("assignment/training/training/policy.py", "assignment/training/training/train_policy.py",
             "assignment/training/planning/agent.py", "assignment/training/data/collect_dagger.py"):
    image = image.add_local_file(Path(__file__).parent / "repo_patch" / _rel, f"{REPO}/{_rel}")

app = modal.App("cis6280-stacking", image=image)
volume = modal.Volume.from_name("cis6280-data", create_if_missing=True)


def sh(cmd, check=True):
    print(f"$ {cmd}", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, shell=True, cwd=REPO)
    print(f"[{time.time() - t0:.0f}s, exit {result.returncode}]", flush=True)
    if check and result.returncode:
        raise RuntimeError(f"command failed: {cmd}")
    return result.returncode


def fetch_checkpoints(names=CHECKPOINTS):
    from huggingface_hub import hf_hub_download
    for name in names:
        if not (CKPT / name).exists():
            hf_hub_download(MODELS_REPO, name, local_dir=CKPT)
            print("downloaded", name, flush=True)
    volume.commit()


def summarize_reports(out_dir):
    """One line per report: mean boxes, >=k rates, grasp, and per-episode timing."""
    rows = []
    for path in sorted(Path(out_dir).glob("*.json")):
        report = json.loads(path.read_text())
        s, eps = report["summary"], report["episodes"]
        rows.append(dict(
            report=path.name[:90], episodes=s["episodes"], mean_boxes=round(s["mean_max_placed"], 3),
            reached={k: round(v, 3) for k, v in s["reached"].items()}, grasped=round(s["grasped"], 3),
            sec_per_episode=round(sum(e["seconds"] for e in eps) / len(eps), 1),
            agent_sec_per_episode=round(sum(e["agent_s"] for e in eps) / len(eps), 1),
            wall_s=report["wall_s"]))
    for row in rows:
        print(json.dumps(row), flush=True)
    return rows


def record_video(step_fn, scene, out_path, goal_frames=None, horizon=1795, label=""):
    """Run one episode and write an mp4 at 10 fps (one frame per agent decision, so 5x real time).

    Top: front and side cameras at 480x360. Bottom: the 128 px frame the agent actually
    sees, and the active subgoal when planning. The banner shows boxes placed so far.
    step_fn(frame) -> (actions (5, 25), subgoal index).
    """
    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    try:
        font = ImageFont.load_default(size=15)
    except TypeError:
        font = ImageFont.load_default()
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False), scene)
    env.reset(("init", scene))
    env.env.resolution = 128
    hi = mujoco.Renderer(env.env.model, height=360, width=480)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out_path, fps=10, codec="libx264", quality=7, macro_block_size=8)
    placed = max_placed = 0
    step = 0
    try:
        for step in range(horizon):
            if step % STRIDE == 0:
                frame = np.concatenate(list(env.env.render()), axis=1)
                block, goal_index = step_fn(frame)
                views = []
                for camera in ("front", "side"):
                    hi.update_scene(env.env.data, camera=camera)
                    views.append(hi.render().copy())
                small = [frame, goal_frames[min(goal_index, len(goal_frames) - 1)] if goal_frames is not None
                         else np.zeros_like(frame)]
                bottom = np.concatenate([np.asarray(Image.fromarray(x).resize((480, 240), Image.NEAREST))
                                         for x in small], axis=1)
                canvas = Image.fromarray(np.concatenate([np.concatenate(views, axis=1), bottom], axis=0))
                draw = ImageDraw.Draw(canvas)
                text = f"{label}   scene {scene}   t={step / 10:5.1f}s   placed {placed} (max {max_placed})"
                if goal_frames is not None:
                    text += f"   subgoal {goal_index + 1}/{len(goal_frames)}"
                draw.rectangle([0, 0, 960, 24], fill=(0, 0, 0))
                draw.text((8, 4), text, fill=(255, 255, 255), font=font)
                draw.rectangle([0, 360, 190, 384], fill=(0, 0, 0))
                draw.text((8, 364), "agent input (128 px)", fill=(255, 230, 0), font=font)
                if goal_frames is not None:
                    draw.rectangle([480, 360, 640, 384], fill=(0, 0, 0))
                    draw.text((488, 364), "active subgoal", fill=(255, 230, 0), font=font)
                writer.append_data(np.asarray(canvas))
            _, _, terminated, truncated, info = env.step(block[step % STRIDE])
            placed = int(info["placed"])
            max_placed = max(max_placed, placed)
            if terminated or truncated:
                break
    finally:
        writer.close()
        hi.close()
        env.close()
    return dict(scene=scene, max_placed=max_placed, final_placed=placed, steps=step + 1, video=str(out_path))


def check_rendering():
    """Render one frame and report which EGL vendor MuJoCo ended up on."""
    code = ("import time, numpy as np; from assignment.training.data.task import StackTaskEnv, TaskConfig; "
            "e = StackTaskEnv(TaskConfig(target_count=4, horizon=1795, terminate_on_ground=False), 100038); "
            "e.reset(('init', 100038)); e.env.resolution = 128; e.env.render(); t = time.time(); "
            "[e.env.render() for _ in range(20)]; print('renders_per_s', round(20 / (time.time() - t), 1)); "
            "from OpenGL import GL; print('GL_RENDERER', GL.glGetString(GL.GL_RENDERER)); e.close()")
    sh(f'python -c "{code}"', check=False)


# Smoke run budget: L4 $0.80/h + 4 cores + 16 GiB = about $1.10/h, hard-capped at 40 minutes (< $0.75).
@app.function(gpu="L4", cpu=4, memory=16384, volumes={"/data": volume}, timeout=40 * 60)
def smoke(scenes: int = 4, workers: int = 4):
    """Minimal check: GPU + rendering work, released policy runs, and how long an episode takes."""
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv", check=False)
    check_rendering()
    sh("python -m unittest tests.test_assignment -v", check=False)
    fetch_checkpoints(["jepa/smwm-c3/model.pt", "policy/df-smwm-c1-sigma04/policy.pt"])
    out = RUNS / "eval-smoke"
    sh(f"python -m assignment.training.planning.evaluate {CKPT}/policy/df-smwm-c1-sigma04/policy.pt "
       f"--world-model {CKPT}/jepa/smwm-c3/model.pt --scenes {scenes} --target-count 4 --horizon 1795 "
       f"--sample-seeds 0 --configs '{{\"generate\":16,\"execute\":1}}' --gpus 0 --workers {workers} "
       f"--out-dir {out}")
    volume.commit()
    return summarize_reports(out)


# CPU only, ~$0.30/h. Capped at 2 h.
@app.function(cpu=4, memory=16384, volumes={"/data": volume}, timeout=2 * 3600)
def download_data():
    """Derived caches (actions + latents) and subgoals, ~13 GB. No GPU."""
    from huggingface_hub import snapshot_download
    fetch_checkpoints()
    snapshot_download(DATA_REPO, repo_type="dataset", local_dir=DATASET,
                      allow_patterns=["derived/*", "goals/*"], max_workers=8)
    volume.commit()
    sh(f"du -sh {DATASET}/derived/* {DATASET}/goals/*", check=False)


# ~$1/h (L4 + 4 cores + 32 GiB). Capped at 2 h (~$2); a 30k-step run should finish well inside that.
@app.function(gpu="L4", cpu=4, memory=32768, volumes={"/data": volume}, timeout=2 * 3600)
def train(context: int = 1, steps: int = 30000, max_sigma: float = 0.04, tag: str = "", history: int = 0,
          state: bool = False, history_dropout: float = 0.3, extra_cache: str = "", init: str = ""):
    """Stage 3 policy on pre-encoded latents (single GPU, data resident on the GPU).

    history=H: the policy also sees its last H executed action blocks. state: it also sees the
    actuator targets it has commanded so far (from its own actions) and the elapsed time.
    """
    variant = ("-state" if state else "") + (f"-h{history}" if history else "") + ("-dagger" if extra_cache else "")
    name = tag or f"df-c{context}{variant}-s{max_sigma:g}-{steps // 1000}k"
    extra = (f"--history {history} --history-dropout {history_dropout} " if history else "") + \
        ("--state " if state else "") + \
        "".join(f"--extra-cache {c} " for c in extra_cache.split(";") if c) + (f"--init {init} " if init else "")
    sh(f"python -m assignment.training.training.train_policy "
       f"--cache {DATASET}/derived/jepa-cache-4cube-20k --latents {DATASET}/derived/latents-smwm-c3 "
       f"--out {RUNS}/{name} --context {context} --max-sigma {max_sigma} --steps {steps} {extra}"
       f"--eval-every 5000 --save-every 10000")
    volume.commit()
    return f"{RUNS}/{name}/policy.pt"


# ~$1.80/h (L4 + 16 cores + 32 GiB). Capped at 2 h (~$3.60).
@app.function(gpu="L4", cpu=16, memory=32768, volumes={"/data": volume}, timeout=2 * 60 * 60)
def evaluate(policies: str = "", scenes: int = 100, seeds: str = "0", kind: str = "df", workers: int = 16,
             out: str = "eval-dev", videos: int = 0):
    """Closed-loop eval. `policies` = comma-separated paths; default = every trained run plus both releases."""
    paths = [p for p in policies.split(",") if p and (Path(p).exists() or print(f"skipping missing {p}"))] or (
        sorted(str(p) for p in RUNS.glob("df-*/policy.pt")) +
        [f"{CKPT}/policy/df-smwm-c1-sigma04/policy.pt", f"{CKPT}/policy/df-smwm-c1/policy.pt"])
    goal = (f"--kind goal --goals {DATASET}/goals/scripted-val300-every80/goals.npz "
            if kind == "goal" else "")
    config = '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' if kind == "goal" else \
        '{"generate":16,"execute":1}'
    sh(f"python -m assignment.training.planning.evaluate {' '.join(paths)} "
       f"--world-model {CKPT}/jepa/smwm-c3/model.pt {goal}--scenes {scenes} --target-count 4 "
       f"--horizon 1795 --sample-seeds {seeds.replace(',', ' ')} --configs '{config}' "
       f"--gpus 0 --workers {workers} --out-dir {RUNS}/{out} --videos {videos}")
    volume.commit()
    return summarize_reports(RUNS / out)


def make_plots():
    """Every relevant figure from whatever exists in the volume, into /data/runs/plots."""
    evals = " ".join(str(p) for p in sorted(RUNS.glob("eval-*")) if p.is_dir())
    sh(f"python plots.py --triage '{RUNS}/triage/*.json' --train '{RUNS}/*/train-log.jsonl' "
       f"--onpolicy {CKPT}/jepa/smwm-c3/onpolicy-train-log.jsonl --evals {evals} --out {RUNS}/plots", check=False)
    volume.commit()


# ~$1.80/h (L4 + 16 cores + 32 GiB). About 5 min per agent or policy on 50 scenes. Capped at 45 min.
# --policy takes a comma-separated list; each is triaged as the student (df) on the same scenes.
@app.function(gpu="L4", cpu=16, memory=32768, volumes={"/data": volume}, timeout=45 * 60)
def triage(agents: str = "scripted,teacher,df", scenes: int = 50, seed: int = 0, policy: str = "", workers: int = 16):
    """Run each agent on the same val scenes, label failures from privileged state, and plot.

    Agents: scripted (privileged reference), teacher (privileged BC that made the data),
    df (visual student, no planning), goal (student + planner).
    """
    from huggingface_hub import hf_hub_download
    fetch_checkpoints()
    if "goal" in agents:
        hf_hub_download(DATA_REPO, GOALS, repo_type="dataset", local_dir=DATASET)
    policies = [p for p in policy.split(",") if p] or [f"{CKPT}/policy/df-smwm-c1-sigma04/policy.pt"]
    for agent in agents.split(","):
        for pol in (policies if agent in ("df", "goal") else policies[:1]):
            missing = not Path(pol).exists() and agent in ("df", "goal")
            if missing:
                print(f"skipping {pol}: not found in the volume", flush=True)
                continue
            p = Path(pol)
            tag = p.parent.name + ("" if p.stem == "policy" else f"-{p.stem}")
            out = RUNS / "triage" / (f"{agent}.json" if agent in ("scripted", "teacher") else f"{agent}-{tag}.json")
            sh(f"python triage.py run --agent {agent} --policy {pol} --world-model {CKPT}/jepa/smwm-c3/model.pt "
               f"--goals {DATASET}/{GOALS} --teacher {CKPT}/bc/step-050000.pt --scenes {scenes} --seed {seed} "
               f"--workers {workers} --out {out}")
            volume.commit()
    make_plots()


@app.function(cpu=2, memory=8192, volumes={"/data": volume}, timeout=15 * 60)
def plots():
    """Regenerate all figures (triage, training curves, world-model finetuning, evals). CPU only, cents."""
    fetch_checkpoints(["jepa/smwm-c3/onpolicy-train-log.jsonl"])
    make_plots()


# ~$1.80/h (L4 + 16 cores + 32 GiB). About 6-7 s of wall time per episode with 16 workers,
# so 800 episodes is roughly 1.5 h (~$2.70). Capped at 2.5 h; finished episodes are kept, so
# a capped run can be resumed or merged with --merge-only.
@app.function(gpu="L4", cpu=16, memory=32768, volumes={"/data": volume}, timeout=150 * 60)
def dagger(policy: str = "", episodes: int = 800, beta: float = 0.3, workers: int = 16, out: str = "dagger-r1",
           merge_only: bool = False):
    """DAgger data: the student drives on new train scenes, the privileged teacher labels each state."""
    fetch_checkpoints()
    policy = policy or f"{RUNS}/df-c2-state-s0.04-20k/policy.pt"
    rc = sh(f"python -m assignment.training.data.collect_dagger --policy {policy} "
            f"--world-model {CKPT}/jepa/smwm-c3/model.pt --teacher {CKPT}/bc/step-050000.pt "
            f"--episodes {episodes} --beta {beta} --workers {workers} --out {RUNS}/{out}"
            + (" --merge-only" if merge_only else ""), check=False)
    volume.commit()
    if rc:
        raise RuntimeError("DAgger collection failed; see the log above")
    return f"{RUNS}/{out}/cache,{RUNS}/{out}/latents"


# ~$1.10/h (L4 + 4 cores + 16 GiB); each scene takes about a minute. Capped at 30 min.
@app.function(gpu="L4", cpu=4, memory=16384, volumes={"/data": volume}, timeout=30 * 60)
def watch(policy: str = "", scenes: str = "100035,100038", kind: str = "df", seed: int = 0, out: str = "videos"):
    """Videos of a policy on chosen val scenes. Use the same scenes and seed to compare policies.

    kind=df: policy only. kind=goal: 16-candidate planner with subgoals (needs download_data first).
    """
    from assignment.training.planning.evaluate import make_agent, scene_goal_frames
    from assignment.training.data.signals import scene_split
    policy = policy or f"{CKPT}/policy/df-smwm-c1-sigma04/policy.pt"
    fetch_checkpoints(["jepa/smwm-c3/model.pt", "policy/df-smwm-c1-sigma04/policy.pt"])
    goals = f"{DATASET}/goals/scripted-val300-every80/goals.npz"
    config = dict(candidates=16, generate=16, execute=1, tau=0.25) if kind == "goal" else dict(generate=16, execute=1)
    agent = make_agent(kind, policy, f"{CKPT}/jepa/smwm-c3/model.pt", config)
    name = Path(policy).parent.name
    results = []
    for scene in [int(x) for x in scenes.split(",")]:
        if scene_split(scene) != "val":
            print(f"warning: scene {scene} is not a val scene", flush=True)
        goal_frames = None
        if kind == "goal":
            goal_frames, init_frame = scene_goal_frames(goals, scene)
            agent.reset(goal_frames, init_frame, scene + 1_000_000 * seed)
            step_fn = lambda f: (agent.step(f), agent.index)  # noqa: E731
        else:
            agent.reset(scene + 1_000_000 * seed)
            step_fn = lambda f: (agent.step(f), 0)  # noqa: E731
        path = RUNS / out / f"{name}.{kind}.scene{scene}.seed{seed}.mp4"
        t0 = time.time()
        row = record_video(step_fn, scene, path, goal_frames, label=f"{name} [{kind}]")
        row["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(row), flush=True)
        results.append(row)
        volume.commit()
    return results


@app.local_entrypoint()
def main(scenes: int = 4):
    for row in smoke.remote(scenes=scenes):
        print(row)


@app.local_entrypoint()
def pipeline(steps: str = "triage,plots", scenes: int = 50, train_steps: int = 30000, contexts: str = "1,2",
             eval_policies: str = "", eval_scenes: int = 100, eval_seeds: str = "0", dagger_policy: str = "",
             dagger_episodes: int = 800, dagger_beta: float = 0.3, dagger_share: float = 0.5,
             dagger_out: str = "dagger-r1"):
    """Several steps in ONE app run, in order. Training runs for different contexts go in parallel.

    --contexts takes variants: "2" (2 frames), "2+state" (plus commanded targets and time),
    "2+state+h2" (plus the last 2 executed action blocks, with history dropout 0.3).

    modal run cis6280_modal.py::pipeline --steps triage,plots
    modal run cis6280_modal.py::pipeline --steps download,train,triage,plots   # triage = the new policies
    Steps: smoke, triage, download, dagger, train, evaluate, plots. A "dagger" step before "train"
    collects DAgger data and trains every variant on original + DAgger data (names end in -dagger).
    """
    order = [x.strip() for x in steps.split(",") if x.strip()]
    trained, extra_cache = [], ""
    for step in order:
        print(f"\n===== {step} =====", flush=True)
        if step == "smoke":
            smoke.remote()
        elif step == "triage":
            if trained:  # policies trained earlier in this run: triage just the student on the same scenes
                for path in trained:
                    triage.remote(agents="df", scenes=scenes, policy=path)
            else:
                triage.remote(scenes=scenes)
        elif step == "download":
            download_data.remote()
        elif step == "dagger":
            data = dagger.remote(policy=dagger_policy, episodes=dagger_episodes, beta=dagger_beta, out=dagger_out)
            extra_cache = f"{data},{dagger_share}"
            print("DAgger data:", data, "share of each batch:", dagger_share, flush=True)
        elif step == "train":
            calls = []
            for c in contexts.split(","):  # "2" or "2+state" or "2+state+h2"
                parts = c.split("+")
                hist = next((int(x[1:]) for x in parts if x.startswith("h")), 0)
                calls.append(train.spawn(context=int(parts[0]), steps=train_steps, state="state" in parts,
                                         history=hist, extra_cache=extra_cache))
            for c, call in zip(contexts.split(","), calls):
                try:
                    trained.append(call.get())
                    print("trained", trained[-1], flush=True)
                except Exception as exc:  # e.g. the 2 h limit: keep going with the checkpoints already saved
                    print(f"training context {c} stopped early ({type(exc).__name__}); "
                          "its step-*.pt checkpoints are still in the volume", flush=True)
        elif step == "evaluate":
            evaluate.remote(policies=eval_policies, scenes=eval_scenes, seeds=eval_seeds, videos=10)
        elif step == "plots":
            plots.remote()
        else:
            raise SystemExit(f"unknown step {step}")
    print("\nDone. Download figures with: modal volume get cis6280-data runs/plots ./plots", flush=True)
