"""At TRUE empty-hand stalls: do policy samples ever go to a box, per the world model + readout?

Also: does the readout agree on predicted vs simulated futures out to 16 blocks (released branching
data), and what does it say about the supplied goal images?
"""
import glob, json, sys
import numpy as np, torch
from assignment.training.planning.agent import GoalPlanningAgent
from experiments.nlpgpu.plan3.readout import load
B = '/mnt/nlpgpu-io1/data/amitr24/cis6280/'
m = json.load(open(B+'runs/plan3-sample75/manifest.json')); f = {k: v['path'] for k, v in m['files'].items()}
a = GoalPlanningAgent(f['policy'], 'cuda', world_model=f['world_model']); R = load(sys.argv[1], 'cuda')
t = lambda x: torch.as_tensor(np.asarray(x), device='cuda', dtype=torch.float32)
mean, std = t(a.a_mean), t(a.a_std)
torch.manual_seed(0); gen = torch.Generator('cuda').manual_seed(0)

@torch.no_grad()
def roll(ctx, acts):
    with a._autocast():
        return a.encoder.rollout(ctx, a.encoder.action_encoder(acts), 16).float()

print('== readout on predicted vs simulated futures, released branching data')
for p in sorted(glob.glob(B+'hf_cache/hub/datasets--*/snapshots/*/onpolicy*/*.npz'))[:3]:
    s = np.load(p); E = {}
    for i in range(0, 64, 2):
        raw = (t(s['chunks'][i])*std+mean).clamp(-1, 1); acts = torch.cat([t(s['past'][i]).expand(16, -1, -1), (raw-mean)/std], 1)
        with torch.no_grad():
            P, Q = R(roll(t(s['ctx'][i]).expand(16, -1, -1), acts)), R(t(s['tgt'][i]))
        for k in ('holding', 'box_dist_cm', 'count'):
            E.setdefault(k, []).append(torch.stack([P[k], Q[k]]).cpu().numpy())
    for k, v in E.items():
        v = np.stack(v); print(p[-9:-4], k, 'corr by block 1/4/8/16', [round(float(np.corrcoef(v[:, 0, :, h].ravel(), v[:, 1, :, h].ravel())[0, 1]), 2) for h in (0, 3, 7, 15)], 'sim mean', v[:, 1].mean().round(2))

print('== goal images: readout (count, holding, box distance) for 4 scenes')
G = {k: v for k, v in np.load(f['goals']).items()}; seeds = G['seeds'].tolist()
bad = []
for i in range(300):
    with torch.no_grad(): r = R(a._encode(G['sub_frames'][i, :G['sub_count'][i]]))
    ref, sub = G['steps'][i], G['sub_steps'][i, :G['sub_count'][i]]
    true = np.array([((ref >= 0) & (ref <= x)).sum() for x in sub]); c = r['count'].round().cpu().numpy(); bad.append((c == true).mean())
    if i in (0, 80, 160, 240): print(seeds[i], ' '.join(f"{int(x)}{'H' if h>.5 else '-'}{d:.0f}" for x, h, d in zip(c, r['holding'].tolist(), r['box_dist_cm'].tolist())), '| true', ''.join(map(str, true)))
print('goal-image count exact', np.mean(bad).round(3))

print('== proposals from stalled, empty-handed states (true labels)')
res = {}
def nudge(blocks, n):
    """Add a smooth wrist-target drift to policy samples: first three action dims, all 5 substeps."""
    out = blocks.clone().view(len(blocks), 16, 5, 25)
    d = torch.randn(len(blocks), 1, 1, 3, device='cuda', generator=gen); d = d/d.norm(dim=-1, keepdim=True)
    amp = torch.rand(len(blocks), 1, 1, 1, device='cuda', generator=gen)*.8+.2; k = torch.randint(1, 9, (len(blocks),), device='cuda', generator=gen)
    on = (torch.arange(16, device='cuda')[None] < k[:, None]).float()[:, :, None, None]
    raw = out*std.view(5, 25)+mean.view(5, 25); raw[..., :3] += d*amp*on
    return ((raw.clamp(-1, 1)-mean.view(5, 25))/std.view(5, 25)).reshape(len(blocks), 16, 125)
for p in sorted(glob.glob(B+'runs/plan3-labels/s*.npz')):
    d = np.load(p); k = [str(x) for x in d['keys']]; Y = d['y']; e = json.loads(str(d['episode'])); st = e['stage_steps']
    last = st[-1]//5 if st else 0
    if e['success'] or len(Y)-last < 140: continue
    for i in range(last+80, len(Y), 40):
        if Y[i, k.index('holding')]: continue
        z = t(d['z'][i]); true = Y[i, k.index('box_dist_cm')]
        with torch.no_grad():
            s = a.policy.sample(((z-a.z_mean)/a.z_std)[None, None].expand(256, -1, -1), 16, 10, 0, gen, a._extra(256))
            s = ((s*std+mean).clamp(-1, 1)-mean)/std
            now = float(R(z)['box_dist_cm'])
            for n, acts in (('policy', s), ('nudged', nudge(s, 256))):
                r = R(roll(z[None, None].expand(256, -1, -1), acts)); mn = r['box_dist_cm'].min(1).values; hd = r['holding'].max(1).values
                res.setdefault(n, []).append([true, now, mn.median().item(), mn[:16].min().item(), mn[:64].min().item(), mn.min().item(), (mn < 12).float().mean().item(), hd[:64].max().item(), (hd > .5).float().mean().item()])
print('columns: true dist, readout dist, median over samples, best of 16, best of 64, best of 256, share reaching <12cm, best hold prob of 64, share predicted to hold')
for n, v in res.items(): v = np.array(v); print(n, len(v), 'mean', v.mean(0).round(2), '| states where best of 64 gets <12cm:', (v[:, 4] < 12).mean().round(2), '| any hold in 64:', (v[:, 7] > .5).mean().round(2))
