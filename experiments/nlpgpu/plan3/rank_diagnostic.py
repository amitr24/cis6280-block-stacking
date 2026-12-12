"""Compare predicted and executed latent rankings in released development rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from assignment.training.planning.agent import GoalPlanningAgent


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('shards', nargs='+', type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    files = {k: v['path'] for k, v in manifest['files'].items()}
    torch.set_num_threads(1)
    agent = GoalPlanningAgent(files['policy'], 'cuda', world_model=files['world_model'])
    goals_by_scene = {}
    with np.load(files['goals'], allow_pickle=False) as goals:
        for i, seed in enumerate(goals['seeds']):
            if int(seed) in manifest['scenes'] or int(seed) in manifest.get('excluded_scenes', []):
                goals_by_scene[int(seed)] = agent._encode(goals['sub_frames'][i, :goals['sub_count'][i]])
    def tensor(x):
        return torch.as_tensor(x, device='cuda', dtype=torch.float32)
    for path in args.shards:
        with np.load(path, allow_pickle=False) as shard:
            for i, scene in enumerate(shard['seed']):
                if int(scene) not in goals_by_scene:
                    continue
                goal = goals_by_scene[int(scene)][int(shard['goal'][i])]
                chunks, past, ctx, actual = (tensor(shard[k][i]) for k in ('chunks', 'past', 'ctx', 'tgt'))
                n, horizon, _ = chunks.shape
                mean, std = tensor(agent.a_mean), tensor(agent.a_std)
                raw = chunks*std+mean
                clipped = (raw.clamp(-1, 1)-mean)/std
                actions = torch.cat((past.expand(n, -1, -1), clipped), dim=1)
                with agent._autocast():
                    pred = agent.encoder.rollout(ctx.expand(n, -1, -1),
                                                 agent.encoder.action_encoder(actions), horizon)
                dist = [(x.float()-goal).square().sum(-1).cpu().numpy() for x in (pred, actual)]
                for h in (1, 4, 8, 16):
                    predicted, observed = (d[:, h-1] for d in dist)
                    winner = int(np.argmin(predicted))
                    rho = float(spearmanr(predicted, observed).statistic)
                    print(json.dumps(dict(scene=int(scene), step=int(shard['step'][i]),
                                          horizon=h, spearman=rho if np.isfinite(rho) else None,
                                          clipped_fraction=float((raw.abs()>1).float().mean()),
                                          top1=winner == int(np.argmin(observed)),
                                          latent_regret=float(observed[winner]-observed.min()),
                                          latent_mse=float((pred[:, h-1].float()-actual[:, h-1]).square().mean()))),
                          flush=True)


if __name__ == '__main__':
    main()
