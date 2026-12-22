"""Extra selectors shipped with the full builder. The decoder build installs an empty table."""
from .batch import select_width
from .denoiser_batch import inspect_denoiser


def select_denoiser(policy, host, folders, budget):
    return select_width(policy, host, folders, budget, inspect_denoiser,
                        by_plan=policy["schema"] == "denoiser-plan-v1", decoder=False)


EXTRA_POLICIES = dict.fromkeys(("denoiser-batch-v1", "denoiser-plan-v1"), select_denoiser)
