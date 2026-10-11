"""Continuous-latent SAC with state-only masks and common action projection."""
from copy import deepcopy
import numpy as np
import torch
from torch import nn


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size):
        self.size, self.ptr, self.n = size, 0, 0
        self.data = {k: np.zeros((size, dim), dtype=np.float32) for k, dim in
            (("obs", obs_dim), ("act", act_dim), ("rew", 1), ("next_obs", obs_dim),
             ("done", 1), ("mask", act_dim), ("next_mask", act_dim))}

    def add(self, obs, action, reward, next_obs, done, mask, next_mask):
        for key, value in zip(self.data, (obs, action, reward, next_obs, done, mask, next_mask)):
            self.data[key][self.ptr] = value
        self.ptr, self.n = (self.ptr + 1) % self.size, min(self.n + 1, self.size)

    def sample(self, count, rng):
        indices = rng.integers(0, self.n, size=count)
        return {k: torch.from_numpy(v[indices]) for k, v in self.data.items()}

    def state(self):
        return dict(size=self.size, ptr=self.ptr, n=self.n,
                    data={k: v[:self.n].copy() for k, v in self.data.items()})

    def restore(self, saved):
        if saved["size"] != self.size or not 0 <= saved["n"] <= self.size:
            raise ValueError("Replay geometry differs")
        self.ptr, self.n = saved["ptr"], saved["n"]
        if not 0 <= self.ptr < self.size or (self.n < self.size and self.ptr != self.n):
            raise ValueError("Invalid replay cursor")
        if set(saved["data"]) != set(self.data):
            raise ValueError("Replay schema differs")
        for key, value in saved["data"].items():
            if value.shape != self.data[key][:self.n].shape or not np.isfinite(value).all():
                raise ValueError("Invalid replay array: " + key)
            self.data[key][:self.n] = value


def mlp(i, o, hidden):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(i, width), nn.ReLU()))
        i = width
    return nn.Sequential(*layers, nn.Linear(i, o))


class SACAgent:
    """Paper value-network SAC: Gaussian actor, one Q, V and a target V.

    Latent tanh outputs are deterministically mapped to shared discrete points /
    qualities by the environment. Fixed alpha is an implementation setting;
    the paper does not report its numerical value.
    """
    def __init__(self, obs_dim, act_dim, s):
        if s.AUTO_ALPHA:
            raise ValueError("Paper value-network SAC uses fixed ALPHA; set AUTO_ALPHA=False")
        self.s, self.device, self.act_dim = s, torch.device(s.DEVICE), act_dim
        self.alpha = float(s.ALPHA)
        self.actor = mlp(obs_dim, 2 * act_dim, s.HIDDEN_DIMS).to(self.device)
        self.q = mlp(obs_dim + act_dim, 1, s.HIDDEN_DIMS).to(self.device)
        self.v = mlp(obs_dim, 1, s.HIDDEN_DIMS).to(self.device)
        self.v_target = deepcopy(self.v)
        for parameter in self.v_target.parameters():
            parameter.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=s.LR)
        self.critic_opt = torch.optim.Adam(self.q.parameters(), lr=s.LR)
        self.value_opt = torch.optim.Adam(self.v.parameters(), lr=s.LR)
        self.updates = 0

    def distribution(self, obs):
        mu, log_std = self.actor(obs).chunk(2, dim=-1)
        return mu, log_std.clamp(-20., 2.)

    def sample(self, obs, mask):
        mu, log_std = self.distribution(obs)
        z = mu + log_std.exp() * torch.randn_like(mu)
        logp = -.5 * ((z - mu) / log_std.exp()).square() - log_std - .5 * np.log(2 * np.pi)
        logp -= 2 * (np.log(2) - z - nn.functional.softplus(-2 * z))
        return z.tanh() * mask, (logp * mask).sum(-1, keepdim=True)

    def act(self, observations, masks, deterministic=False):
        with torch.no_grad():
            obs = torch.as_tensor(np.asarray(observations), dtype=torch.float32, device=self.device)
            mask = torch.as_tensor(np.asarray(masks), dtype=torch.float32, device=self.device)
            if deterministic:
                action = self.distribution(obs)[0].tanh() * mask
            else:
                action, _ = self.sample(obs, mask)
        return action.cpu().numpy()

    def update(self, batch):
        b = {k: value.to(self.device) for k, value in batch.items()}
        # Eq.38/39: r + gamma * target V(next state), never target Q.
        with torch.no_grad():
            q_target = b["rew"] + self.s.GAMMA * (1 - b["done"]) * self.v_target(b["next_obs"])
        pair = torch.cat((b["obs"], b["act"]), -1)
        critic_loss = .5 * (self.q(pair) - q_target).square().mean()
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        # Eq.35/36: V(s) regresses to E[Q(s,a) - alpha log pi(a|s)].
        with torch.no_grad():
            action, logp = self.sample(b["obs"], b["mask"])
            v_target = self.q(torch.cat((b["obs"], action), -1)) - self.alpha * logp
        value_loss = .5 * (self.v(b["obs"]) - v_target).square().mean()
        self.value_opt.zero_grad(set_to_none=True)
        value_loss.backward()
        self.value_opt.step()

        for parameter in self.q.parameters():
            parameter.requires_grad_(False)
        action, logp = self.sample(b["obs"], b["mask"])
        # The V baseline in Eq.45 is independent of actor parameters.
        actor_loss = (self.alpha * logp - self.q(torch.cat((b["obs"], action), -1))
                      + self.v(b["obs"]).detach()).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        for parameter in self.q.parameters():
            parameter.requires_grad_(True)
        # Eq.42: only the target value network receives a Polyak update.
        with torch.no_grad():
            for source, target in zip(self.v.parameters(), self.v_target.parameters()):
                target.lerp_(source, self.s.TAU)
        self.updates += 1
        values = [critic_loss.item(), actor_loss.item(), value_loss.item(), self.alpha]
        if not np.isfinite(values).all() or not all(
                torch.isfinite(p).all() for net in self.networks().values() for p in net.parameters()):
            raise RuntimeError("Nonfinite SAC update; resume the last episode checkpoint")
        return dict(zip(("critic_loss", "actor_loss", "value_loss", "alpha"), values))

    def networks(self):
        return dict(actor=self.actor, q=self.q, v=self.v, v_target=self.v_target)

    def state(self, training=False):
        saved = dict(networks={k: n.state_dict() for k, n in self.networks().items()},
                     alpha=self.alpha, updates=self.updates)
        if training:
            saved["optimizers"] = dict(actor=self.actor_opt.state_dict(),
                critic=self.critic_opt.state_dict(), value=self.value_opt.state_dict())
        return saved

    def restore(self, saved, training=False):
        if set(saved["networks"]) != set(self.networks()) or saved["alpha"] != self.alpha:
            raise ValueError("SAC structure / fixed temperature differs; start a new run")
        for key, net in self.networks().items():
            net.load_state_dict(saved["networks"][key], strict=True)
            if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
                raise ValueError("Nonfinite SAC checkpoint")
        self.updates = int(saved["updates"])
        if self.updates < 0:
            raise ValueError("Invalid SAC update count")
        if training:
            for key, optimizer in (("actor", self.actor_opt), ("critic", self.critic_opt), ("value", self.value_opt)):
                optimizer.load_state_dict(saved["optimizers"][key])

    def sizes(self):
        return {k: sum(p.numel() for p in net.parameters()) for k, net in self.networks().items()}
