"""Predeclared ablations. Default scoring candidates match official (unclipped) predictions.

Legacy controls isolate pre-rollout action clipping used in rounds 1/2.
No automatic adaptive_horizon: unexecuted suffix errors are counterfactual.
"""
BASE = dict(candidates=16, generate=16, execute=1, tau=.25)
def config(**kw):
    return dict(BASE, **kw)

CONFIGS = {
    'baseline': config(),
    'alpha50': config(mode='alpha'),
    'skip48': config(skip=48),
    'skip_alpha': config(skip=48, mode='alpha'),
    'sustain2': config(mode='sustain', sustain=2),
    'sustain4': config(mode='sustain', sustain=4),
    'multi_horizon': config(mode='multi'),
    'multi_horizon_alpha': config(mode='multi_alpha'),
    'gated_lookahead': config(mode='alpha', lookahead=.25),
    'terminal32': config(candidates=32),
    'consensus32': config(candidates=32, consensus=.5),
    'clip_only': config(clip=True),
    'alpha50_legacy': config(mode='alpha', clip=True),
    'skip48_legacy': config(skip=48, clip=True, legacy_skip=True),
    # Available follow-ups; do not advance untested combinations as if ablated.
    'skip_sustain': config(skip=48, mode='sustain', sustain=2),
    'skip_multi_alpha': config(skip=48, mode='multi_alpha'),
    'skip_alpha32': config(candidates=32, skip=48, mode='alpha'),
    'consensus_skip_alpha': config(candidates=32, skip=48, mode='alpha', consensus=.5),
    'context_risk': config(mode='alpha', context_risk=1.),
    'alpha50_recovery': config(mode='alpha', clip=True, recover=True),
    'alpha50_recovery48': config(mode='alpha', clip=True, recover=True, recovery_candidates=48),
    'alpha50_c64': config(mode='alpha', clip=True, candidates=64),
    'alpha50_context': config(mode='alpha', clip=True, context_risk=1.),
    'alpha50_warm': config(mode='alpha', clip=True, warm_start=True),
}
SCREEN = tuple(list(CONFIGS)[:14])
CONTROLS = ('baseline', 'alpha50', 'alpha50_legacy')
