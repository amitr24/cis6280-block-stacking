import numpy as np
import torch
from assignment.training.planning.agent import GoalPlanningAgent as Baseline
from assignment.training.data.cache import STRIDE, RAW_ACTION_DIM

class RefinedGoalAgent(Baseline):
    """Inference-only controller; inputs are RGB, supplied goals, RNG and own actions."""
    def __init__(self,*args, alpha=0., adaptive=False, patience=24, warm=False,
                 refine=0, perturb=0.12, rho=.75, rounds=1, elites=4,
                 grad=0, grad_lr=.025, grad_radius=.20, grad_every=1,
                 residual_chunk=2, lookahead=0., **kw):
        super().__init__(*args,**kw)
        self.alpha,self.adaptive,self.patience=alpha,adaptive,patience
        self.warm,self.refine,self.perturb,self.rho=warm,refine,perturb,rho
        self.rounds,self.elites=rounds,elites
        self.grad,self.grad_lr,self.grad_radius,self.grad_every=grad,grad_lr,grad_radius,grad_every
        self.residual_chunk,self.lookahead=residual_chunk,lookahead
        self.encoder.requires_grad_(False).eval()
        self.policy.requires_grad_(False).eval()
        self.mean_t=torch.as_tensor(self.a_mean,device=self.device)
        self.std_t=torch.as_tensor(self.a_std,device=self.device)
    def reset(self,*args,**kw):
        super().reset(*args,**kw)
        self.previous=None
        self.ticks=0
        self.stale=0
        self.best_observed=float('inf')
    def goal_index(self,z):
        old=self.index
        idx=super().goal_index(z)
        if idx!=old:
            self.stale=0
            self.best_observed=float('inf')
            self.previous=None
        if getattr(self,'adaptive',False):
            d=float((z-self.goals[idx]).square().sum())
            if d < self.best_observed*.98:
                self.best_observed=d
                self.stale=0
            else:
                self.stale+=1
            # Skip only if observed latent is appreciably nearer to next supplied goal.
            if idx+1<len(self.goals) and self.stale>=self.patience:
                nxt=float((z-self.goals[idx+1]).square().sum())
                if nxt < .9*d:
                    self.index+=1
                    self.previous=None
                    self.stale=0
                    self.best_observed=float('inf')
        return self.index
    def feasible(self,a):
        return ((a*self.std_t+self.mean_t).clamp(-1,1)-self.mean_t)/self.std_t
    def rollout(self,blocks,differentiable=False):
        n=len(blocks)
        past=self.executed[-(len(self.frames)-1):] if len(self.frames)>1 else []
        acts=torch.cat([torch.stack(past)[None].expand(n,-1,-1),blocks],1) if past else blocks
        hist=torch.stack(self.frames)[None].expand(n,-1,-1)
        if not differentiable:
            with self._autocast():
                return self.encoder.rollout(hist,self.encoder.action_encoder(acts),self.generate).float()
        # Official rollout is @no_grad. Same predictor and context indexing, no weight updates.
        # FP32 for stable gradients; inference ranking below still uses official autocast.
        act=self.encoder.action_encoder(acts.float())
        for _ in range(self.generate):
            window=hist[:,-self.encoder.cfg.context:]
            first=hist.size(1)-window.size(1)
            pred=self.encoder.predict(window,act[:,first:first+window.size(1)])[:,-1:]
            hist=torch.cat([hist,pred],1)
        return hist[:,-self.generate:].float()
    def objective(self,pred,goal):
        d=(pred-goal).square().sum(-1)
        score=(1-self.alpha)*d[:,-1]+self.alpha*d.min(-1).values
        if self.lookahead and self.index+1<len(self.goals):
            nxt=(pred[:,-1]-self.goals[self.index+1]).square().sum(-1)
            # Favor next-goal progress only if current goal was approached.
            gate=torch.exp(-d.min(-1).values/self.gap[self.index].clamp_min(1e-5))
            score=score+self.lookahead*gate*nxt
        return score
    def rank(self,a,goal,anchor=None):
        score=self.objective(self.rollout(a),goal)
        if anchor is not None:
            score=score+.05*self.gap[self.index].clamp_min(1e-5)*(a-anchor).square().mean((1,2))
        return torch.nan_to_num(score,nan=float('inf'),posinf=float('inf'),neginf=float('inf'))
    def gradient_refine(self,anchors,goal):
        # Optimize shared residuals, not the full action trajectory. Keep original elites.
        with torch.enable_grad():
            K=(self.generate+self.residual_chunk-1)//self.residual_chunk
            delta=torch.zeros(len(anchors),K,anchors.shape[-1],device=self.device,requires_grad=True)
            opt=torch.optim.Adam([delta],lr=self.grad_lr)
            for _ in range(self.grad):
                opt.zero_grad(set_to_none=True)
                a=self.feasible(anchors+delta.repeat_interleave(self.residual_chunk,1)[:,:self.generate])
                d=self.objective(self.rollout(a,True),goal)
                scale=self.gap[self.index].clamp_min(1e-5)
                loss=(d/scale+.05*delta.square().mean((1,2))).sum()
                if not torch.isfinite(loss): break
                loss.backward()
                if delta.grad is None or not torch.isfinite(delta.grad).all(): break
                torch.nn.utils.clip_grad_norm_([delta],1.)
                opt.step()
                with torch.no_grad(): delta.clamp_(-self.grad_radius,self.grad_radius)
            return self.feasible(anchors+delta.detach().repeat_interleave(self.residual_chunk,1)[:,:self.generate])
    @torch.no_grad()
    def step(self,frame):
        z=self._encode(frame[None])[0]
        self.frames=(self.frames+[z])[-self.encoder.cfg.context:]
        self.history=(self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal=self.goals[self.goal_index(z)]
        self.ticks+=1
        if not self.queue:
            pctx=[self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            n=self.candidates
            a=self.feasible(self.policy.sample(torch.stack(pctx)[None].expand(n,-1,-1),
                           self.generate,self.n_steps,self.lag,self.generator))
            if self.warm and self.previous is not None:
                a=torch.cat([a,self.previous[None]],0)
            scores=self.rank(a,goal)
            best=a[scores.argmin()].clone()
            best_score=scores.min()
            # Per-anchor trust region; use exact originals as candidates.
            for _ in range(self.rounds if self.refine else 0):
                top=a[scores.argsort()[:self.elites]]
                anchors=top[torch.arange(self.refine,device=self.device)%len(top)]
                eps=torch.randn(anchors.shape,device=self.device,generator=self.generator)
                for t in range(1,self.generate):
                    eps[:,t]=self.rho*eps[:,t-1]+(1-self.rho**2)**.5*eps[:,t]
                trial=self.feasible(anchors+self.perturb*eps)
                trial_scores=self.rank(trial,goal,anchors)
                j=trial_scores.argmin()
                if trial_scores[j]<best_score:
                    best,best_score=trial[j].clone(),trial_scores[j]
                a=torch.cat([a,trial],0)
                scores=torch.cat([scores,trial_scores],0)
            if self.grad and self.ticks%self.grad_every==0:
                anchors=a[scores.argsort()[:min(2,self.elites)]].detach()
                trial=self.gradient_refine(anchors,goal)
                scores2=self.rank(trial,goal,anchors)
                j=scores2.argmin()
                if scores2[j]<best_score: best=trial[j].clone()
            raw=np.clip(best[:self.execute].cpu().numpy()*self.a_std+self.a_mean,-1,1)
            self.queue=list(raw.reshape(-1,STRIDE,RAW_ACTION_DIM))
            self.previous=torch.cat([best[self.execute:],best[-1:].expand(self.execute,-1)],0)
        block=self.queue.pop(0)
        self.executed=(self.executed+[torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device)])[-self.encoder.cfg.context:]
        return block

# Expanded quality-first planner. All extra computation is online, with frozen weights.
class TournamentAgent(RefinedGoalAgent):
    def __init__(self,*args, score_mode='min', prefix_weight=0., goal_mode='base',
                 cem_iters=0, cem_pop=32, cem_sigma=.15, cem_modes=4,
                 denoise=0, denoise_temp=.25, beam=0, beam_branch=8,
                 robust=0, robust_sigma=.025, robust_weight=.3, restarts=1,
                 grad_elites=2, grad_schedule='always', **kw):
        super().__init__(*args,**kw)
        self.score_mode,self.prefix_weight,self.goal_mode=score_mode,prefix_weight,goal_mode
        self.cem_iters,self.cem_pop,self.cem_sigma,self.cem_modes=cem_iters,cem_pop,cem_sigma,cem_modes
        self.denoise,self.denoise_temp=denoise,denoise_temp
        self.beam,self.beam_branch=beam,beam_branch
        self.robust,self.robust_sigma,self.robust_weight=robust,robust_sigma,robust_weight
        self.restarts,self.grad_elites,self.grad_schedule=restarts,grad_elites,grad_schedule
    def objective(self,pred,goal):
        d=(pred-goal).square().sum(-1)
        gap=self.gap[self.index].clamp_min(1e-5)
        if self.score_mode=='softmin':
            v=d/gap
            closest=-.1*torch.logsumexp(-v/.1,dim=1)+.1*np.log(v.shape[1])
            score=((1-self.alpha)*v[:,-1]+self.alpha*closest)*gap
        elif self.score_mode=='mean':
            score=(1-self.alpha)*d[:,-1]+self.alpha*d.mean(1)
        elif self.score_mode=='tail':
            score=(1-self.alpha)*d[:,-1]+self.alpha*d[:,-max(1,d.shape[1]//4):].mean(1)
        elif self.score_mode=='ordered' and self.index+1<len(self.goals):
            nxt=(pred-self.goals[self.index+1]).square().sum(-1)
            # Only credit a future goal AFTER approaching the current one.
            prior=torch.cummin(d,dim=1).values
            score=(1-self.alpha)*d[:,-1]+self.alpha*(prior+.5*nxt).min(1).values
        else:
            score=super().objective(pred,goal)
        if self.prefix_weight:
            score=score+self.prefix_weight*d[:,:max(1,d.shape[1]//4)].mean(1)
        return score
    def goal_index(self,z):
        prev=self.index
        idx=super().goal_index(z)
        mode=getattr(self,'goal_mode','base')
        if mode=='nearest' and idx+1<len(self.goals):
            # Observation only, forward at most one goal when appreciably closer.
            d=(z-self.goals[idx:idx+2]).square().sum(-1)
            if d[1]<.65*d[0] and d[1]<.75*self.gap[idx+1]:
                self.index+=1
        elif mode=='relative' and idx+1<len(self.goals):
            d=(z-self.goals[idx:idx+2]).square().sum(-1)
            if d[1]/self.gap[idx+1].clamp_min(1e-5)<.5*d[0]/self.gap[idx].clamp_min(1e-5) and d[1]<d[0]:
                self.index+=1
        if self.index!=prev:
            self.previous=None; self.stale=0; self.best_observed=float('inf')
        return self.index
    def correlated_noise(self,shape):
        e=torch.randn(shape,device=self.device,generator=self.generator)
        for t in range(1,shape[1]):
            e[:,t]=self.rho*e[:,t-1]+(1-self.rho**2)**.5*e[:,t]
        return e
    def rank(self,a,goal,anchor=None):
        # Chunk large inference populations to fit smaller Colab GPUs.
        if len(a)<=64: return super().rank(a,goal,anchor)
        return torch.cat([super(TournamentAgent,self).rank(a[i:i+64],goal,None if anchor is None else anchor[i:i+64])
                          for i in range(0,len(a),64)])
    def robust_rank(self,a,goal):
        base=self.rank(a,goal)
        if not self.robust: return base
        vals=[]
        for _ in range(self.robust):
            trial=self.feasible(a+self.robust_sigma*self.correlated_noise(a.shape))
            vals.append(self.rank(trial,goal))
        v=torch.stack(vals)
        return (1-self.robust_weight)*base+self.robust_weight*v.mean(0)
    def multimodal_cem(self,a,goal):
        # Maintain separate elite-centered distributions instead of averaging incompatible grasps.
        k=min(self.cem_modes,len(a))
        centers=a[self.rank(a,goal).argsort()[:k]].clone()
        anchor=centers.clone()
        sig=torch.full_like(centers,self.cem_sigma)
        per=max(4,self.cem_pop//k)
        for _ in range(self.cem_iters):
            trial=self.feasible((centers[:,None]+sig[:,None]*self.correlated_noise((k*per,self.generate,a.shape[-1])).reshape(k,per,self.generate,-1)).flatten(0,1))
            trial=trial.reshape(k,per,self.generate,-1)
            trial[:,0]=centers
            flat=trial.flatten(0,1)
            scores=self.rank(flat,goal,anchor[:,None].expand_as(trial).flatten(0,1)).reshape(k,per)
            ids=scores.argsort(1)[:,:max(2,per//4)]
            top=trial[torch.arange(k,device=self.device)[:,None],ids]
            centers=top.mean(1)
            sig=top.std(1,unbiased=False).clamp(.025,self.cem_sigma)
            a=torch.cat([a,top.flatten(0,1),centers],0)
        return a
    def policy_redenoise(self,a,pctx):
        # Partial rectified-flow resampling around selected policy trajectories.
        t0=self.denoise_temp
        x=(1-t0)*a+t0*torch.randn(a.shape,device=self.device,generator=self.generator)
        z=torch.stack(pctx)[None].expand(len(a),-1,-1)
        for j in range(self.denoise):
            t=t0*(1-j/self.denoise)
            tt=torch.full(x.shape[:2],t,device=self.device)
            with self._autocast(): v=self.policy(z,x,tt).float()
            x=x-(t0/self.denoise)*v
        return self.feasible(x)
    def imagined_beam(self,a,goal):
        # Re-propose suffixes from predicted midpoint context; no simulator.
        # Keep first half from candidate, generate remaining half from predicted latents.
        h=self.generate//2
        if h<1: return a
        top=a[self.rank(a,goal).argsort()[:self.beam]]
        pred=self.rollout(top)
        pc=self.policy.cfg.context
        hist=torch.cat([torch.stack(self.frames)[None].expand(len(top),-1,-1),pred[:,:h]],1)
        ctx=hist[:,-pc:]
        if ctx.shape[1]<pc: ctx=torch.cat([ctx[:,:1].expand(-1,pc-ctx.shape[1],-1),ctx],1)
        ctx=(ctx-self.z_mean)/self.z_std
        ctx=ctx.repeat_interleave(self.beam_branch,0)
        with self._autocast():
            suffix=self.policy.sample(ctx,self.generate-h,self.n_steps,self.lag,self.generator)
        prefix=top[:,:h].repeat_interleave(self.beam_branch,0)
        return torch.cat([a,self.feasible(torch.cat([prefix,suffix],1))],0)
    @torch.no_grad()
    def step(self,frame):
        z=self._encode(frame[None])[0]
        self.frames=(self.frames+[z])[-self.encoder.cfg.context:]
        self.history=(self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal=self.goals[self.goal_index(z)]
        self.ticks+=1
        if not self.queue:
            pctx=[self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            # Multiple batches limit peak memory while retaining broad search.
            candidates=[]
            for _ in range(self.restarts):
                for start in range(0,self.candidates,64):
                    count=min(64,self.candidates-start)
                    candidates.append(self.feasible(self.policy.sample(torch.stack(pctx)[None].expand(count,-1,-1),
                           self.generate,self.n_steps,self.lag,self.generator)))
            a=torch.cat(candidates,0)
            if self.warm and self.previous is not None: a=torch.cat([a,self.previous[None]],0)
            scores=self.rank(a,goal)
            # Local correlated search, keep originals and penalize deviation.
            for _ in range(self.rounds if self.refine else 0):
                top=a[scores.argsort()[:self.elites]]
                anchors=top[torch.arange(self.refine,device=self.device)%len(top)]
                trial=self.feasible(anchors+self.perturb*self.correlated_noise(anchors.shape))
                scores=torch.cat([scores,self.rank(trial,goal,anchors)])
                a=torch.cat([a,trial])
            if self.cem_iters: a=self.multimodal_cem(a,goal)
            if self.beam: a=self.imagined_beam(a,goal)
            if self.denoise:
                top=a[self.rank(a,goal).argsort()[:self.elites]]
                a=torch.cat([a,self.policy_redenoise(top,pctx)])
            scores=self.rank(a,goal)
            if self.grad and self.ticks%self.grad_every==0:
                top=a[scores.argsort()[:self.grad_elites]].detach()
                # Optional gate: refine only when no candidate reaches a reasonable goal region.
                if self.grad_schedule!='hard' or scores.min()>.25*self.gap[self.index]:
                    trial=self.gradient_refine(top,goal)
                    # Accept refinements only if improvement survives a trust-region penalty.
                    q=self.rank(trial,goal,top)
                    a=torch.cat([a,trial])
                    scores=torch.cat([scores,q])
            if self.robust:
                top=a[scores.argsort()[:max(self.elites,4)]]
                best=top[self.robust_rank(top,goal).argmin()]
            else: best=a[scores.argmin()]
            raw=np.clip(best[:self.execute].cpu().numpy()*self.a_std+self.a_mean,-1,1)
            self.queue=list(raw.reshape(-1,STRIDE,RAW_ACTION_DIM))
            self.previous=torch.cat([best[self.execute:],best[-1:].expand(self.execute,-1)],0)
        block=self.queue.pop(0)
        self.executed=(self.executed+[torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device)])[-self.encoder.cfg.context:]
        return block
