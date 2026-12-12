"""Stage 3. Train the diffusion-forcing latent policy (single GPU, data resident on the GPU).

Checkpoints hold EMA weights plus everything the closed-loop agent needs
(encoder path, latent mean/std, and action mean/std).

--precision fp16 trains with float16 autocast and dynamic loss scaling, for GPUs without
native bfloat16 (e.g. T4), where the default (auto) would train in float32.
--resume continues exactly where an interrupted run stopped (model, EMA, optimizer,
learning-rate schedule, loss scale, random state), from <out>/train-state.pt, which is
rewritten at every --save-every.
"""
import argparse
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch

from assignment.training.training.jepa import amp_dtype, autocast
from assignment.training.training.policy import (DFPolicy, LatentData, MixedData, PolicyConfig, hand_constants,
                                                  load_policy, save_policy)


@torch.no_grad()
def evaluate(model, val, generator, dtype, batch=4096):
    z, actions, mask, extra = val.sample(generator, batch)
    with autocast(dtype):
        loss = float(model.loss(z, actions, mask, generator, extra))
        out = dict(val_loss=loss)
        for h in sorted({1, 4, model.cfg.horizon}):
            for lag in (0, 1) if h > 1 else (0,):
                pred = model.sample(z, h, lag=lag, generator=generator, extra=extra)
                err = (pred-actions[:, :h]).square().mean(-1)
                m = mask[:, :h]
                out[f'mse_h{h}_lag{lag}_first'] = float(err[:, 0][m[:, 0]].mean())
                out[f'mse_h{h}_lag{lag}_all'] = float((err*m).sum()/m.sum())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--latents', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--context', type=int, default=1)
    p.add_argument('--horizon', type=int, default=16)
    p.add_argument('--dim', type=int, default=512)
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--steps', type=int, default=200000)
    p.add_argument('--warmup', type=int, default=2000)
    p.add_argument('--ema', type=float, default=.999)
    p.add_argument('--eval-every', type=int, default=5000)
    p.add_argument('--save-every', type=int, default=20000)
    p.add_argument('--max-sigma', type=float, default=None, help='Train only on episodes with action noise <= this')
    p.add_argument('--history', type=int, default=0, help='Past executed action blocks given to the policy')
    p.add_argument('--state', action='store_true', help='Give the policy its commanded actuator targets + time')
    p.add_argument('--history-dropout', type=float, default=0., help='Drop the whole history for this share of samples')
    p.add_argument('--extra-cache', action='append', default=[],
                   help='More training data as CACHE,LATENTS,SHARE (e.g. DAgger data; SHARE of each batch)')
    p.add_argument('--init', type=Path, default=None, help='Start from this policy checkpoint (same config)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--precision', choices=('auto', 'bf16', 'fp16', 'fp32'), default='auto',
                   help='auto: bf16 where native, else fp32; fp16 uses loss scaling (for T4-class GPUs)')
    p.add_argument('--resume', action='store_true', help='Continue from <out>/train-state.pt if it exists')
    p.add_argument('--hand-constants', type=Path, default=None,
                   help='JSON from hand_constants() (e.g. assets/hand_constants.json), so --state training '
                        'needs no MuJoCo; default: build the hand environment and read them')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = dict(auto=amp_dtype(training=True), bf16=torch.bfloat16, fp16=torch.float16,
                 fp32=torch.float32)[args.precision]
    consts = None
    if args.state:
        consts = json.loads(args.hand_constants.read_text()) if args.hand_constants else hand_constants()
    train = LatentData(args.cache, args.latents, 'train', args.context, args.horizon, device, args.max_sigma,
                       args.history, consts)
    val = train.split_view('val', args.max_sigma)   # same arrays, val anchors (no second copy in memory)
    if args.extra_cache:
        parts, shares = [train], []
        for spec in args.extra_cache:
            cache, latents, share = spec.split(',')
            parts.append(LatentData(cache, latents, 'train', args.context, args.horizon, device, None,
                                    args.history, consts))
            shares.append(float(share))
        train = MixedData(parts, [1-sum(shares)]+shares)
    stats = json.loads((args.latents/'latents.json').read_text())
    cfg = PolicyConfig(latent_dim=stats['dim'], context=args.context, horizon=args.horizon, dim=args.dim,
                       depth=args.depth, heads=args.heads, mlp=4*args.dim, history=args.history, state=args.state,
                       history_dropout=args.history_dropout, **(consts or {}))
    model = DFPolicy(cfg).to(device)
    if args.init:
        start, _ = load_policy(args.init, device)
        if asdict(start.cfg) != asdict(cfg):
            raise ValueError(f'--init policy config differs: {asdict(start.cfg)} vs {asdict(cfg)}')
        model.load_state_dict(start.state_dict())
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay_params, other_params = [], []
    for name, prm in model.named_parameters():
        (decay_params if prm.ndim >= 2 and name != 'pos' else other_params).append(prm)
    opt = torch.optim.AdamW([dict(params=decay_params, weight_decay=args.weight_decay),
                             dict(params=other_params, weight_decay=0.)],
                            lr=args.lr, betas=(.9, .95), fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/args.warmup)*.5*(1+math.cos(
        math.pi*min(1., s/args.steps))))
    info = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, encoder=stats['model'],
                latents=str(args.latents), z_mean=stats['mean'], z_std=stats['std'],
                action_mean=train.a_mean.tolist(), action_std=train.a_std.tolist(),
                train_anchors=len(train.anchors), val_anchors=len(val.anchors),
                parameters=sum(prm.numel() for prm in model.parameters()))
    (args.out/'run.json').write_text(json.dumps(dict(config=asdict(cfg), **info), indent=1))
    print(json.dumps(dict(stage='start', train_anchors=len(train.anchors), val_anchors=len(val.anchors),
                          parameters=info['parameters'])), flush=True)
    gen = torch.Generator(device).manual_seed(args.seed)
    val_gen = torch.Generator(device)
    scaler = torch.amp.GradScaler(device, enabled=dtype == torch.float16)
    state_path, first_step = args.out/'train-state.pt', 1
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        if st['steps'] != args.steps or st['config'] != asdict(cfg):
            raise ValueError(f'--resume: {state_path} is from a run with steps={st["steps"]} / another config')
        model.load_state_dict(st['model'])
        ema.load_state_dict(st['ema'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        scaler.load_state_dict(st['scaler'])
        gen.set_state(st['gen'].to(gen.get_state().device))
        torch.set_rng_state(st['cpu_rng'])
        first_step = st['step']+1
        print(json.dumps(dict(stage='resume', step=st['step'])), flush=True)

    def save_state(step):
        tmp = state_path.with_suffix('.tmp')
        torch.save(dict(step=step, steps=args.steps, config=asdict(cfg), model=model.state_dict(),
                        ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), gen=gen.get_state(), cpu_rng=torch.get_rng_state()), tmp)
        tmp.replace(state_path)

    log = open(args.out/'train-log.jsonl', 'a')
    t0, running = time.time(), []
    for step in range(first_step, args.steps+1):
        z, actions, mask, extra = train.sample(gen, args.batch)
        with autocast(dtype):
            loss = model.loss(z, actions, mask, gen, extra)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
        scaler.step(opt)
        scaler.update()
        sched.step()
        with torch.no_grad():
            ema_decay = min(args.ema, (1+step)/(10+step))
            for e, m in zip(ema.parameters(), model.parameters()):
                e.lerp_(m, 1-ema_decay)
        running.append((loss.item(), grad))
        if step % 100 == 0 or step == args.steps:
            losses, grads = zip(*running)
            finite = [g for g in grads if math.isfinite(g)]   # fp16: overflow steps are skipped by the scaler
            loss_avg, grad_avg = sum(losses)/len(losses), (sum(finite)/len(finite) if finite else float('nan'))
            row = dict(step=step, loss=loss_avg, grad_norm=grad_avg, lr=sched.get_last_lr()[0],
                       steps_per_s=len(running)/(time.time()-t0))
            if scaler.is_enabled():
                row['loss_scale'] = scaler.get_scale()
            running, t0 = [], time.time()
            if step % args.eval_every == 0 or step == args.steps:
                val_gen.manual_seed(1234)
                row['eval'] = evaluate(ema, val, val_gen, dtype)
                print(json.dumps(row), flush=True)
            log.write(json.dumps(row)+'\n')
            log.flush()
        if step % args.save_every == 0 or step == args.steps:
            save_policy(args.out/f'step-{step:06d}.pt', ema, dict(info, step=step))
            save_state(step)
    save_policy(args.out/'policy.pt', ema, dict(info, step=args.steps))


if __name__ == '__main__':
    main()
