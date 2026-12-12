"""Released-weight action-equivalence check, on supplied frames, without simulator access."""
import numpy as np
import torch
from assignment.training.planning.agent import GoalPlanningAgent
from assignment.training.planning.evaluate import scene_goal_frames
from .agent import ScoringAgent
from .configs import BASE


def check(m):
    f = m['files']
    goals, init = scene_goal_frames(f['goals']['path'], m['smoke_scene'])
    agents = [cls(f['policy']['path'], 'cuda', world_model=f['world_model']['path'], **BASE)
              for cls in (GoalPlanningAgent, ScoringAgent)]
    for a in agents:
        a.reset(goals, init, 20261212)
    frames = [init]+list(goals[:4])
    for frame in frames:
        actions = [a.step(frame) for a in agents]
        np.testing.assert_array_equal(*actions)
        torch.testing.assert_close(agents[0].last_distance, agents[1].last_distance, rtol=0, atol=0)
    result = dict(manifest=m['id'], frames=len(frames), exact_actions=True, exact_terminal_scores=True,
                  scored_rollouts=agents[1].diagnostics['rollouts'], gpu=torch.cuda.get_device_name(0))
    del agents
    torch.cuda.empty_cache()
    print('GPU PARITY', result, flush=True)
    return result
