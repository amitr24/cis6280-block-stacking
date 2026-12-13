"""Offline diagnostic: latent distance from every pilot video frame to every subgoal of its scene."""
import glob, json, sys
from pathlib import Path
import imageio.v2 as iio, numpy as np, torch
from assignment.training.planning.agent import GoalPlanningAgent
m = json.load(open('/mnt/nlpgpu-io1/data/amitr24/cis6280/runs/plan3-sample75/manifest.json'))
f = {k: v['path'] for k, v in m['files'].items()}
a = GoalPlanningAgent(f['policy'], 'cuda', world_model=f['world_model'])
G = np.load(f['goals']); seeds = G['seeds'].tolist()
out = {}
for p in sorted(glob.glob(sys.argv[1]+'/video/*.mp4')):
    n = Path(p).stem; i = seeds.index(int(n.split('.')[1][1:]))
    F = np.stack([x for x in iio.get_reader(p)])[:, :128]
    z = torch.cat([a._encode(F[j:j+64]) for j in range(0, len(F), 64)])
    g = a._encode(G['sub_frames'][i, :G['sub_count'][i]]); g0 = a._encode(G['init_frames'][i][None])
    out[n+'/d'] = torch.cdist(z, g).square().cpu().numpy().astype(np.float32)
    out[n+'/gap'] = (g-torch.cat([g0, g[:-1]])).square().sum(-1).cpu().numpy()
    out[n+'/ref'] = G['steps'][i]; out[n+'/sub'] = G['sub_steps'][i, :G['sub_count'][i]]
    print(n, F.shape, out[n+'/d'].shape, flush=True)
np.savez(sys.argv[2], **out)
