"""DAgger data: the visual student drives, the privileged teacher labels every state it visits.

For each train-split scene the student policy (LatentPolicyAgent) runs a full episode. At every
block boundary (every STRIDE control steps) we record

  * the frame's latent, encoded by the policy's own frozen encoder (raw, not normalized),
  * the teacher's clean 5-step block for that exact simulator state (the training target),
  * the block actually executed: the teacher's with probability beta, otherwise the student's.
    Executed blocks feed the history / commanded-state inputs; labels are never used for that.

Output is a cache in the derived layout that LatentData reads, plus labels.f32:

  OUT/cache/index.json     episodes (start, length, split='train', control_steps, ...) + action stats
  OUT/cache/actions.f32    (frames, 125) executed blocks
  OUT/cache/labels.f32     (frames, 125) teacher blocks (training targets)
  OUT/cache/placed.u8      (frames,) boxes stacked in the goal zone at each frame (for a progress head)
  OUT/latents/latents.f16  (frames, 192) raw latents
  OUT/latents/latents.json the policy's latent statistics, so normalization matches its training data

Episodes are written one file each under OUT/episodes/ as they finish, so a stopped run resumes.

  python -m assignment.training.data.collect_dagger --policy P --world-model W --teacher bc/step-050000.pt \\
      --episodes 1000 --beta 0.3 --workers 16 --out runs/dagger-r1
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE

HORIZON = 1795
_W = {}


def init_worker(counter, gpus, policy, world_model):
    with counter.get_lock():
        rank = counter.value
        counter.value += 1
    gpu = gpus[rank % len(gpus)]
    os.environ['MUJOCO_GL'] = 'egl'
    os.environ['MUJOCO_EGL_DEVICE_ID'] = str(gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch
    torch.set_num_threads(1)
    from assignment.training.planning.agent import LatentPolicyAgent
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _W['agent'] = LatentPolicyAgent(policy, device, execute=1, world_model=world_model)


def teacher_block(teacher, sim):
    """The privileged teacher's clean (STRIDE, 25) block for the current state, without stepping."""
    import torch
    with torch.no_grad():
        chunk = teacher.model(torch.from_numpy(teacher.observe(sim))[None])[0].numpy()
    return np.clip(chunk[:STRIDE], -1, 1).astype(np.float32)


def episode(job):
    scene, teacher_path, beta, out, horizon = job
    path = Path(out)/'episodes'/f'{scene}.npz'
    if path.exists():
        return scene, 'exists'
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    from assignment.training.data.teacher import BCPolicy
    t0 = time.time()
    agent = _W['agent']
    agent.reset(scene)
    env = StackTaskEnv(TaskConfig(target_count=4, horizon=horizon, terminate_on_ground=False), scene)
    env.reset(('init', scene))
    env.env.resolution = 128
    sim = env.env
    teacher = BCPolicy(sim, dict(checkpoint=teacher_path, execute=STRIDE))
    rng = np.random.default_rng(scene)
    z_mean = agent.z_mean.cpu().numpy()
    z_std = agent.z_std.cpu().numpy()
    latents, executed, labels, from_teacher, placed_at = [], [], [], [], []
    placed = max_placed = 0
    steps = 0
    for k in range(horizon//STRIDE):
        frame = np.concatenate(list(sim.render()), axis=1)
        snapshot = (list(agent.done_blocks), None if agent.targets is None else agent.targets.copy(),
                    agent.done_steps)
        student = agent.step(frame)
        label = teacher_block(teacher, sim)
        use_teacher = rng.random() < beta
        block = label if use_teacher else student
        if use_teacher:  # the agent must remember what was actually executed, not what it proposed
            agent.done_blocks, agent.targets, agent.done_steps = snapshot
            agent._record(block)
        z = agent.history[-1].float().cpu().numpy()*z_std+z_mean
        latents.append(z.astype(np.float16))
        executed.append(block.reshape(-1))
        labels.append(label.reshape(-1))
        from_teacher.append(use_teacher)
        placed_at.append(placed)  # boxes stacked when this frame was rendered
        done = False
        for a in block:
            _, _, terminated, truncated, info = env.step(a)
            steps += 1
            placed = int(info['placed'])
            max_placed = max(max_placed, placed)
            if terminated or truncated:
                done = True
                break
        if done:
            break
    # Final frame (no action) so the last block has a successor, as in the derived cache.
    frame = np.concatenate(list(sim.render()), axis=1)
    import torch
    with agent._autocast(), torch.no_grad():
        z = agent.encoder.encode(torch.from_numpy(frame).to(agent.device)[None, None])[0, 0].float().cpu().numpy()
    latents.append(z.astype(np.float16))
    executed.append(np.zeros(STRIDE*RAW_ACTION_DIM, np.float32))
    labels.append(np.zeros(STRIDE*RAW_ACTION_DIM, np.float32))
    placed_at.append(placed)
    env.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp.npz')
    np.savez(tmp, latents=np.stack(latents), actions=np.stack(executed).astype(np.float32),
             labels=np.stack(labels).astype(np.float32), teacher_executed=np.array(from_teacher),
             placed=np.array(placed_at, np.uint8),
             control_steps=steps - steps % STRIDE, max_placed=max_placed, final_placed=placed,
             seconds=time.time()-t0)
    os.replace(tmp, path)
    return scene, dict(max_placed=max_placed, frames=len(latents), seconds=round(time.time()-t0, 1))


def merge(out, policy):
    """Concatenate finished episodes into the derived-cache layout."""
    import torch
    out = Path(out)
    info = torch.load(policy, map_location='cpu', weights_only=False)['info']
    files = sorted((out/'episodes').glob('*.npz'), key=lambda p: int(p.stem.split('.')[0]))
    files = [f for f in files if not f.name.endswith('.tmp.npz')]
    (out/'cache').mkdir(parents=True, exist_ok=True)
    (out/'latents').mkdir(parents=True, exist_ok=True)
    episodes, start = [], 0
    with open(out/'cache/actions.f32', 'wb') as fa, open(out/'cache/labels.f32', 'wb') as fl, \
            open(out/'latents/latents.f16', 'wb') as fz, open(out/'cache/placed.u8', 'wb') as fp:
        for f in files:
            d = np.load(f)
            n = len(d['latents'])
            fa.write(d['actions'].astype(np.float32).tobytes())
            fl.write(d['labels'].astype(np.float32).tobytes())
            fz.write(d['latents'].astype(np.float16).tobytes())
            fp.write(d['placed'].astype(np.uint8).tobytes())
            episodes.append(dict(episode_id=f'dagger-{f.stem}', scene_seed=int(f.stem), start=start, length=n,
                                 split='train', sigma=0., control_steps=int(d['control_steps']),
                                 placed=int(d['max_placed']), outcome='dagger',
                                 teacher_share=float(d['teacher_executed'].mean())))
            start += n
    mean = np.asarray(info['action_mean'], np.float32)[:RAW_ACTION_DIM]
    std = np.asarray(info['action_std'], np.float32)[:RAW_ACTION_DIM]
    (out/'cache/index.json').write_text(json.dumps(dict(
        frames=start, episodes=episodes, action_mean=mean.tolist(), action_std=std.tolist(),
        source=dict(kind='dagger', policy=str(policy)))))
    (out/'latents/latents.json').write_text(json.dumps(dict(
        dim=len(info['z_mean']), mean=info['z_mean'], std=info['z_std'], model=info['encoder'])))
    placed = [e['placed'] for e in episodes]
    summary = dict(episodes=len(episodes), frames=start, student_mean_boxes=float(np.mean(placed)) if placed else None)
    print(json.dumps(summary), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', required=True)
    p.add_argument('--world-model', required=True)
    p.add_argument('--teacher', required=True, help='Privileged BC teacher checkpoint (bc/step-050000.pt)')
    p.add_argument('--episodes', type=int, default=1000)
    p.add_argument('--start-seed', type=int, default=500000, help='Train-split scenes are taken from here up')
    p.add_argument('--beta', type=float, default=.3, help='Probability of executing the teacher block')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--gpus', default='0')
    p.add_argument('--out', required=True)
    p.add_argument('--horizon', type=int, default=HORIZON, help='Control steps per episode (shorter only for tests)')
    p.add_argument('--merge-only', action='store_true')
    args = p.parse_args()
    if not args.merge_only:
        from assignment.training.data.signals import scene_split
        scenes, s = [], args.start_seed
        while len(scenes) < args.episodes:
            if scene_split(s) == 'train':
                scenes.append(s)
            s += 1
        jobs = [(sc, args.teacher, args.beta, args.out, args.horizon) for sc in scenes]
        ctx = mp.get_context('spawn')
        gpus = [int(g) for g in args.gpus.split(',')]
        t0, done = time.time(), 0
        with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init_worker,
                                 initargs=(ctx.Value('i', 0), gpus, args.policy, args.world_model)) as pool:
            for fut in as_completed([pool.submit(episode, j) for j in jobs]):
                scene, res = fut.result()
                done += 1
                print(json.dumps(dict(done=done, of=len(jobs), scene=scene, result=res,
                                      elapsed_s=round(time.time()-t0))), flush=True)
    merge(args.out, args.policy)


if __name__ == '__main__':
    main()
