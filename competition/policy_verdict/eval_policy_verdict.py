"""Halo's `scripts/environments/inference/eval_env.py` with the `policy_verdict` environment registered: the eval
builds its environment in this process, so importing the module first is enough. Takes eval_env.py's flags."""

import verdict_env  # noqa: F401 - registers policy_verdict

from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
