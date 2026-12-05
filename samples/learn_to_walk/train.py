# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Train standing with PPO, then fit a command-conditioned walking head."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import multiprocessing
from pathlib import Path

import numpy as np
import torch
from torch import nn

from walker import DT, GOAL, JOINTS, REPLAY_NOISE, REPLAY_WALK_DELAY, Snapshot, Walker, make_model, publish


DURATION = 10.0
EVAL_SEEDS = (1001, 1002, 1003)


def network(inputs, outputs, final_gain):
    layers = [nn.Linear(inputs, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, outputs)]
    for layer in layers[::2]:
        nn.init.orthogonal_(layer.weight, np.sqrt(2))
        nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(layers[-1].weight, final_gain)
    return nn.Sequential(*layers)


class PPO:
    def __init__(self, inputs):
        self.actor = network(inputs, len(JOINTS), 0.02)
        self.critic = network(inputs, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((len(JOINTS),), -1.5))
        self.params = [*self.actor.parameters(), *self.critic.parameters(), self.log_std]
        self.optimizer = torch.optim.Adam(self.params, lr=0.00035)

    def distribution(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.clamp(-3, 0).exp())

    def snapshot(self, phase, update, score=0, distance=0, upright=0):
        return Snapshot(phase, update, score, distance, upright,
                        tuple(layer.weight.detach().numpy().copy() for layer in self.actor[::2]),
                        tuple(layer.bias.detach().numpy().copy() for layer in self.actor[::2]))

    def update(self, rollout, rng):
        obs, latent, old_logp, values, rewards, done, next_value = rollout
        advantages = torch.empty_like(rewards)
        gae = torch.zeros_like(next_value)
        for t in reversed(range(len(rewards))):
            live = 1 - done[t]
            delta = rewards[t] + 0.99 * next_value * live - values[t]
            gae = delta + 0.99 * 0.95 * live * gae
            advantages[t] = gae
            next_value = values[t]
        targets = (advantages + values).flatten()
        advantages = advantages.flatten()
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=advantages.numel() > 1) + 1e-8)
        obs = obs.flatten(0, 1)
        latent = latent.flatten(0, 1)
        old_logp = old_logp.flatten()
        for _ in range(5):
            for indices in np.array_split(rng.permutation(len(obs)), max(1, len(obs) // 256)):
                dist = self.distribution(obs[indices])
                ratio = (dist.log_prob(latent[indices]).sum(dim=1) - old_logp[indices]).exp()
                adv = advantages[indices]
                policy_loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                value_loss = (self.critic(obs[indices]).squeeze(1) - targets[indices]).square().mean()
                loss = policy_loss + 0.5 * value_loss - 0.0015 * dist.entropy().sum(dim=1).mean()
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, 0.7)
                self.optimizer.step()
        return value_loss.detach().item()


class Batch:
    def __init__(self, model, count, rng):
        self.envs = [Walker(model) for _ in range(count)]
        self.rng = rng
        self.obs = np.stack([self.reset(env) for env in self.envs])

    def reset(self, env):
        return env.reset(self.rng.integers(2**31), walking=False, delay=0)

    @torch.no_grad()
    def rollout(self, agent, steps):
        n, obs_size = self.obs.shape
        obs = torch.empty(steps, n, obs_size)
        latent = torch.empty(steps, n, len(JOINTS))
        logp, value, reward, done = (torch.empty(steps, n) for _ in range(4))
        for t in range(steps):
            obs[t] = torch.from_numpy(self.obs)
            dist = agent.distribution(obs[t])
            latent[t] = dist.sample()
            logp[t] = dist.log_prob(latent[t]).sum(dim=1)
            value[t] = agent.critic(obs[t]).squeeze(1)

            for i, (env, action) in enumerate(zip(self.envs, latent[t].tanh().numpy())):
                next_obs, r, fell = env.step(action)
                timed_out = env.steps * DT >= DURATION
                done[t, i] = fell or timed_out
                reward[t, i] = r
                # A time limit is not a fall. Keep its terminal-state value.
                if timed_out and not fell:
                    reward[t, i] += 0.99 * agent.critic(torch.from_numpy(next_obs)).item()
                self.obs[i] = self.reset(env) if done[t, i] else next_obs
        next_value = agent.critic(torch.from_numpy(self.obs)).squeeze(1)
        return obs, latent, logp, value, reward, done, next_value


@dataclass
class Trial:
    reward: float
    distance: float
    upright: float
    drift: float
    reached: bool
    stopped: bool
    support: int
    work: float


def trial(model, snapshot, seed, walking, seconds=DURATION):
    env = Walker(model)
    obs = env.reset(seed, walking, delay=REPLAY_WALK_DELAY, noise=REPLAY_NOISE if walking else 1)
    reward, travel, drift = 0.0, 0.0, 0.0
    for _ in range(round(seconds / DT)):
        obs, r, fell = env.step(snapshot.action(obs))
        reward += r
        travel = max(travel, env.distance)
        if not walking or env.steps * DT < REPLAY_WALK_DELAY:
            drift = max(drift, abs(env.distance))
        if fell:
            break
    support = int(env.single_support.min())
    reached = env.goal_at is not None and support >= 5
    return Trial(reward * DT, travel, env.steps * DT, drift, reached,
                 reached and not fell and abs(env.distance - GOAL) < 0.45 and abs(env.data.qvel[0]) < 0.2,
                 support, env.work)


def stand(args, model, report, cancelled):
    rng = np.random.default_rng(args.seed)
    initial = Walker(model).reset(args.seed, walking=False, delay=0)
    agent = PPO(len(initial))
    batch = Batch(model, args.envs, rng)
    best, champion = None, None
    value_loss = None
    report(phase="stand", step=0, limit=args.stand_updates, value_loss=None,
           validation_step=None, validation_value=None)
    for update in range(args.stand_updates + 1):
        if cancelled():
            return None
        if update:
            value_loss = agent.update(batch.rollout(agent, args.horizon), rng)
        report(step=update, value_loss=value_loss, samples=update * args.envs * args.horizon)
        if update % args.evaluate_every and update != args.stand_updates:
            continue
        snapshot = agent.snapshot("stand", update)
        results = [trial(model, snapshot, seed, False) for seed in EVAL_SEEDS]
        ready = all(r.upright >= DURATION and r.drift <= 0.25 for r in results)
        snapshot.score = float(np.mean([r.reward for r in results]))
        snapshot.upright = min(r.upright for r in results)
        rank = (ready, snapshot.upright, snapshot.score)
        improved = best is None or rank > best
        if improved:
            publish(args.checkpoint, snapshot)
            best, champion = rank, snapshot
            report(best_phase=snapshot.phase, best_update=snapshot.update)
        report(validation_step=update, validation_value=snapshot.upright,
               drift=float(max(r.drift for r in results)))
        print(f"stand {update:4d} | upright {snapshot.upright:4.1f}s | drift {max(r.drift for r in results):.2f}m "
              f"| work {np.mean([r.work for r in results]):.0f}J | {'ready' if ready else 'learning'}"
              f"{' | published' if improved else ''}", flush=True)
        if update >= args.min_stand_updates and ready:
            break
    if args.walk_updates and not best[0]:
        raise SystemExit("Standing target unmet. Rerun with a larger --stand-updates budget.")
    return champion


# Each search worker owns its model and runs its own contact solves.
_search_model = None
_search_stand = None


def start_worker(standing):
    global _search_model, _search_stand
    _search_model, _search_stand = make_model(), standing


def rank_gait(weights):
    policy = replace(_search_stand, phase="walk", gait=weights)
    values = []
    for seed in EVAL_SEEDS[:2]:
        result = trial(_search_model, policy, seed, True, seconds=7)
        values.append(2.9 * min(result.distance, GOAL) + 0.4 * result.upright
                      + 0.028 * min(result.support, 45) + 3 * result.reached + 6 * result.stopped
                      - 0.00025 * result.work - 0.7 * (result.upright < 7))
    return 0.5 * (min(values) + np.mean(values))


def walk(args, model, standing, report, cancelled):
    rng = np.random.default_rng(args.seed)
    # A modest alternating knee excitation seeds exploration of swing rather than a two-legged push.
    mean = np.array([[0.12, -0.32, -0.20], [0, 0.75, 0], [0, 0, 0.50], [0, 0, 0], [0, 0, 0]])
    spread = np.full(mean.shape, 0.5)
    elite = mean
    best = None
    report(phase="walk", step=0, limit=args.walk_updates,
           validation_step=None, validation_value=None)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=start_worker, initargs=(standing,),
                             mp_context=context) as pool:
        for generation in range(args.walk_updates + 1):
            if cancelled():
                return
            if generation:
                draws = mean + spread * rng.normal(size=(args.population, *mean.shape))
                candidates = [elite, *draws]
                quality = []
                for score in pool.map(rank_gait, candidates, chunksize=4):
                    if cancelled():
                        pool.shutdown(cancel_futures=True)
                        return
                    quality.append(score)
                order = np.argsort(quality)
                retained = np.asarray([candidates[i] for i in order[-max(3, args.population // 6):]])
                mean = 0.25 * mean + 0.75 * retained.mean(axis=0)
                spread = np.maximum(0.065, 0.25 * spread + 0.75 * retained.std(axis=0))
                elite = retained[-1]
            report(step=generation, candidates=generation * (args.population + 1))
            if generation % args.evaluate_every and generation != args.walk_updates:
                continue
            snapshot = replace(standing, phase="walk", update=standing.update + generation, gait=elite)
            # The last seed was held out of the cross-entropy search.
            results = [trial(model, snapshot, seed, True) for seed in EVAL_SEEDS]
            snapshot.score = float(np.mean([r.reward for r in results]))
            snapshot.distance = float(np.mean([r.distance for r in results]))
            snapshot.upright = min(r.upright for r in results)
            reached, stopped = sum(r.reached for r in results), sum(r.stopped for r in results)
            rank = (reached, stopped, float(np.mean([min(r.distance, GOAL) for r in results])),
                    snapshot.upright, snapshot.score)
            improved = best is None or rank > best
            if improved:
                best = rank
                publish(args.checkpoint, snapshot)
                report(best_phase=snapshot.phase, best_update=snapshot.update)
            report(validation_step=generation, validation_value=snapshot.distance,
                   goals=reached, trials=len(results))
            print(f"walk  {generation:4d} | upright {snapshot.upright:4.1f}s | travel {snapshot.distance:.2f}m "
                  f"| goal {reached}/{len(results)} | stop {stopped}/{len(results)}"
                  f"{' | published' if improved else ''}", flush=True)
            if stopped == len(results):
                break
    print(f"Published policy walked to the goal in {best[0]}/{len(EVAL_SEEDS)} validation trials; "
          f"{best[1]} also stopped upright.", flush=True)


def train(args, report=None, cancelled=None):
    if report is None:
        def report(**_):
            pass
    if cancelled is None:
        def cancelled():
            return False
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = make_model()
    standing = stand(args, model, report, cancelled)
    if standing is not None and args.walk_updates and not cancelled():
        walk(args, model, standing, report, cancelled)
    report(state="stopped" if cancelled() else "complete")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("walker-best.npz"))
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--envs", type=int, default=24)
    parser.add_argument("--horizon", type=int, default=192)
    parser.add_argument("--stand-updates", type=int, default=180)
    parser.add_argument("--min-stand-updates", type=int, default=12)
    parser.add_argument("--walk-updates", type=int, default=80, help="maximum walking search generations")
    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--evaluate-every", type=int, default=4)
    args = parser.parse_args(argv)
    if min(args.envs, args.horizon, args.stand_updates, args.evaluate_every) < 1 or args.walk_updates < 0:
        parser.error("environment count, horizon, standing updates, and evaluation interval must be positive")
    if args.population < 3 or args.workers < 1:
        parser.error("the walk search needs a population of at least three and at least one worker")
    if not 0 <= args.min_stand_updates <= args.stand_updates:
        parser.error("--min-stand-updates must be within the standing phase")
    return args


if __name__ == "__main__":
    train(parse_args())
