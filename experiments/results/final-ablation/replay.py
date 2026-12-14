"""Single-GPU reproduction of a development arm. Outputs never overwrite the archive."""
import argparse
import csv
import json
import os
from pathlib import Path

report = json.loads(Path(__file__).with_name('report.json').read_text())
parser = argparse.ArgumentParser()
parser.add_argument('arm', choices=report['configs'])
parser.add_argument('output', type=Path)
args = parser.parse_args()
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from assignment.training.planning import evaluate as E
from assignment.training.planning.agent import GoalPlanningAgent
from experiments.official.agent import ScoringAgent
from experiments.official.probe_refine import RefineAgent
from component_agent import TrioAgent

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
cfg = report['configs'][args.arm]
cls = (GoalPlanningAgent if args.arm == 'baseline' else
       TrioAgent if 'experiment' in cfg else
       RefineAgent if 'refinement' in cfg else ScoringAgent)
agent = cls(os.environ['POLICY'], 'cuda', world_model=os.environ['WORLD_MODEL'], **cfg)
E.make_agent = lambda *unused: agent
task = dict(target_count=4, horizon=1795, terminate_on_ground=False)
with args.output.open('x', newline='') as f:
    w = csv.writer(f)
    w.writerow(['planner','scene','seed','peak','agent_s'])
    for scene in report['scenes']:
        for seed in report['seeds']:
            ep = E.run_episode(('goal',os.environ['POLICY'],os.environ['WORLD_MODEL'],
                                cfg,scene,task,128,None,os.environ['GOALS'],seed))
            w.writerow([args.arm,scene,seed,ep['max_placed'],ep['agent_s']])
            f.flush()
