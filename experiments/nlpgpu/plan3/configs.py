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
    # Focused hybrid screen: identical clipping, horizon and execution interval.
    'alpha50_c128': config(mode='alpha', clip=True, candidates=128),
    'reachable_c128': config(mode='alpha', clip=True, candidates=128, reachable=True),
    **{f'{mode}_c128': config(mode='alpha', clip=True, candidates=128, probe='linear_probe.pt',
                             stall_fix=mode) for mode in ('grasp_retry', 'preservation')},
    'alpha50_c192': config(mode='alpha', clip=True, candidates=192),
    'alpha50_c256': config(mode='alpha', clip=True, candidates=256),
    'sustain2_c64': config(mode='sustain', sustain=2, clip=True, candidates=64),
    'lookahead_c64': config(mode='alpha', lookahead=.25, clip=True, candidates=64),
    **{f'probe_{m}_c64': config(mode='alpha', clip=True, candidates=64, probe='linear_probe.pt', refinement=m) for m in ('cost','grad','grad_denoise')},
    'alpha50_denoise_c128': config(mode='alpha', clip=True, candidates=128, probe='linear_probe.pt',
                                  refinement='alpha_denoise'),
    **{f'alpha50_{mode}_c128': config(mode='alpha', clip=True, candidates=128, probe='linear_probe.pt',
                                     refinement=f'alpha_{mode}') for mode in ('grad', 'grad_denoise')},
    'alpha50_grad_release_c128': config(mode='alpha', clip=True, candidates=128, probe='linear_probe.pt',
                                      refinement='alpha_grad', release_probe='release_probe.pt'),
    'alpha50_grad_adaptive_c128': config(mode='alpha', clip=True, candidates=128, probe='linear_probe.pt',
                                       refinement='alpha_grad', adaptive_step=True),
    **{f'probe_{mode}_c128': config(mode='alpha', clip=True, candidates=128, probe='linear_probe.pt',
                                  refinement=mode) for mode in ('cost', 'grad', 'denoise', 'grad_denoise')},
    'probe_coherence_c64': config(mode='alpha', clip=True, candidates=64, probe='linear_probe.pt', selection='coherence'),
    'probe_c64': config(mode='alpha', clip=True, candidates=64, probe='linear_probe.pt'),
    'coherence_c64': config(mode='alpha', clip=True, candidates=64, selection='coherence'),
    'support_c64': config(mode='alpha', clip=True, candidates=64, selection='support'),
    'support_c128': config(mode='alpha', clip=True, candidates=128, selection='support'),
    'alpha50_context': config(mode='alpha', clip=True, context_risk=1.),
    'alpha50_warm': config(mode='alpha', clip=True, warm_start=True),
    # Step back to the grasp subgoals after a stall; _skip alternates with moving one past it.
    'regrasp_c64': config(mode='alpha', clip=True, candidates=64, regrasp=3),
    'regrasp_skip_c64': config(mode='alpha', clip=True, candidates=64, regrasp=3, regrasp_skip=True),
    # State-aware planners (state_agent.py): one added idea each.
    **{f'{s}_c64': config(mode='alpha', clip=True, candidates=64, state=s, readout='readout.pt',
                          readout_sha='a06683e1e21b46254a89647778dcc148871d92d7af3b8b76a8484facb088a1fa')
       for s in ('state', 'value', 'hybrid')},
    **{f'{s}_c64': config(mode='alpha', clip=True, candidates=64, state=s, stuck=24, readout='readout.pt',
                          readout_sha='a06683e1e21b46254a89647778dcc148871d92d7af3b8b76a8484facb088a1fa')
       for s in ('rescue', 'guard')},
}
SCREEN = tuple(list(CONFIGS)[:14])
CONTROLS = ('baseline', 'alpha50', 'alpha50_legacy')
