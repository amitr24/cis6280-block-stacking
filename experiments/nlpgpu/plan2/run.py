"""Round 2 runner: same queue, resume, stages and report as sweep/sweep.py, with this folder's configs and agent.

  run.py smoke | work | report
Also saves each episode's latents and box count per block (runs/plan2/traces) for later analysis.
"""
import importlib.util, json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
C = load('configs', HERE/'configs.py')          # sweep.py's "import configs" now gets these
S = load('sweep_core', HERE.parent/'sweep'/'sweep.py')
TRACES = S.OUT/'traces'
DEVICE = os.environ.get('PLAN2_DEVICE', 'cuda')
_boxes = []

def setup_gpu():
    import torch
    from assignment.training.data import task as T
    from assignment.training.planning import evaluate as E
    torch.set_num_threads(1)
    class Env(T.StackTaskEnv):                  # only records the box count evaluate.py already reads
        def step(self, action):
            out = super().step(action); _boxes.append(out[-1]['placed']); return out
    T.StackTaskEnv = Env
    def make_agent(kind, checkpoint, world_model, config):
        key = json.dumps(config, sort_keys=True)
        if key not in E._worker:
            from assignment.training.planning.plan_agent import PlanAgent, TracedBaseline
            E._worker.clear(); torch.cuda.empty_cache()
            kw = dict(config, world_model=world_model)
            if kw.pop('advanced', False):
                E._worker[key] = PlanAgent(checkpoint, DEVICE, value=os.environ['PLAN2_VALUE'], **kw)
            else:
                E._worker[key] = TracedBaseline(checkpoint, DEVICE, **kw)
        return E._worker[key]
    E.make_agent = make_agent
    return E, torch.cuda.get_device_name(0) if DEVICE == 'cuda' else DEVICE

_run = S.run
def run(E, name, scene, ps, task=S.TASK):
    import torch
    _boxes.clear()
    r = _run(E, name, scene, ps, task)
    if task is S.TASK:
        TRACES.mkdir(parents=True, exist_ok=True)
        z = torch.stack(next(iter(E._worker.values())).trace).cpu().numpy().astype(np.float16)
        tmp = TRACES/f'.{name}.s{scene}.p{ps}.{S.ME}.npz'
        np.savez(tmp, z=z, boxes=np.array(_boxes, np.int8)); tmp.replace(TRACES/f'{name}.s{scene}.p{ps}.npz')
    return r

def promote():
    t = S.table(S.load(1))
    full = max(r['n'] for r in t)
    ok = [r['name'] for r in t if r['n'] >= .9*full and r['ratio'] <= 3 and r['name'] != 'baseline']
    return dict(names=['baseline']+[n for n in ok if n in C.PURE][:C.PROMOTE['pure']]
                + [n for n in ok if n in C.VALUE][:C.PROMOTE['value']])

S.setup_gpu, S.run, S.promote = setup_gpu, run, promote
if __name__ == '__main__':
    for d in (S.EPS, S.CLAIMS, S.FAILS):
        d.mkdir(parents=True, exist_ok=True)
    dict(smoke=S.smoke, work=S.work, report=S.report)[sys.argv[1]]()
