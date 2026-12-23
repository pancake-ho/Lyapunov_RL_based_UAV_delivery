"""Read PPO trajectories serialized before the package reorganization."""
import pickle
import torch


class Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "hppo.ppo" and name == "Transition":
            from proposed.models.ppo import Transition
            return Transition
        return super().find_class(module, name)


def load_bundle(path):
    from proposed.common import checkpoint
    return torch.load(path, map_location="cpu", pickle_module=checkpoint, weights_only=False)
