# Harbor

verifiers offers built-in support for Harbor via the `HarborTaskset` class. Creating a Harbor-based taskset is straightforward in most cases:


```python
import verifiers.v1 as vf
from verifiers.v1.tasksets.harbor import HarborConfig, HarborTask, HarborTaskset

# Set the dataset to the same name as registered in the Harbor registry
class TerminalBench2Config(HarborConfig):
    dataset: str = "terminal-bench/terminal-bench-2"


# The data will get loaded automatically
class TerminalBench2Taskset(HarborTaskset, vf.Taskset[HarborTask, TerminalBench2Config]):
    pass
```

You can also write custom code for your tasksets. A common customization is to set images for tasks that don’t come with one in their `task.toml`:

```python
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from verifiers.v1.tasksets.harbor import HarborConfig, HarborTask, HarborTaskset

IMAGE_TEMPLATE = "registry.example.com/openthoughts/{task}:latest"


class OpenThoughtsTBLiteConfig(HarborConfig):
    dataset: Literal["openthoughts/openthoughts-tblite"] = "openthoughts/openthoughts-tblite"
    # Tell verifiers to use the pre-built image
    ignore_dockerfile: bool = True


class OpenThoughtsTBLiteTaskset(HarborTaskset, vf.Taskset[HarborTask, OpenThoughtsTBLiteConfig]):
    def load(self) -> list[HarborTask]:
        # Use the public image instead to avoid building the image at runtime; the row
        # data is frozen, so rebuild each task around an updated copy.
        return [
            HarborTask(
                task.data.model_copy(
                    update={"image": IMAGE_TEMPLATE.format(task=Path(task.data.task_dir).name)}
                ),
                task.config,
            )
            for task in super().load()
        ]
```

To create and reuse images for your tasksets, build the Dockerfile with Docker and push it to a registry, then set the resulting image reference as the task's `image` field.

On the `prime` runtime any pullable image reference just works: the first sandbox to use an image makes the platform build and cache what it needs from it (for VM sandboxes this build can take ~10 minutes — the eval dashboard marks affected rollouts as `build` and a warning is logged); every later sandbox on the same reference starts in seconds.

## Additional features

By default, each task's declared agent and verifier timeouts are ignored (`ignore_timeouts = true`): Harbor task timeouts are authored against Harbor's own runtime, so enforcing them confounds model capability with the speed of your inference stack. Set `ignore_timeouts = false` (or pass `--no-taskset.ignore-timeouts`) to apply them, e.g. for a faithful comparison against the Harbor implementation.

With `ignore_timeouts = false`, every Harbor taskset can also be modified with a `timeout_multiplier`, and any Harbor taskset with a `resource_multiplier`:

```toml
[taskset]
id = "MY_TASKSET"
ignore_timeouts = false
timeout_multiplier = 2.0
resource_multiplier = 2.0
```

The `timeout_multiplier` multiplies both the agent and verifier timeout, while the `resource_multiplier` multiplies the task's CPU, memory and disk space. You might want to use these multipliers when the tasks set too tight limits and/or the agent is slow.

## Verifier environments

Harbor tasks grade either in the runtime the agent used (shared, the default) or in a fresh one (separate), declared per task in `task.toml` via `[verifier].environment_mode` or the mere presence of a `[verifier.environment]` table. verifiers follows each task's declaration automatically — there are no new knobs.

In separate mode, grading runs in a fresh container/sandbox on the same runtime provider: a new runtime is started from the agent runtime's resolved config, re-pointed at `[verifier.environment].docker_image` (applying any declared `cpus`/`memory_mb`/`storage_mb`/`gpus`/`workdir`) or, without one, at the task's own image — Harbor's "fresh copy of `[environment]`". `tests/` is staged from the host as in shared mode; Harbor would instead bake it into an image built from `tests/Dockerfile`, and since verifiers never builds images, a `[verifier.environment]` without `docker_image` is rejected when `tests/Dockerfile` exists, unless `ignore_dockerfile` (then the verifier runs on the task's image — equivalent to Harbor's built verifier image when `tests/Dockerfile` merely does `FROM` the task image plus a COPY of `tests/`, as DeepSWE-style tasks do, since the host `tests/` is staged into the fresh copy anyway). Before grading, a task-root `pre_artifacts.sh` (a Pier/DataCurve convention, not stock Harbor) runs in the agent runtime if present — best-effort, separate mode only — so it can capture the agent's work into `/logs/artifacts` (e.g. a `git diff` patch); a failure just grades the base state. Then `/logs/artifacts/` and every top-level `artifacts` entry (main service only) are copied from the agent runtime into the verifier runtime at the same absolute paths.

The score follows Harbor's read order: in separate mode `/logs/verifier/reward.json` (its `reward` key) is read first, falling back to `/logs/verifier/reward.txt`. Shared mode reads `reward.txt` only — shared-mode datasets may write sub-scores to `reward.json` next to their 0/1 `reward.txt` signal, and their behavior is unchanged.

Not supported: compose sidecar artifacts (an `artifacts` entry with a `service` other than `main`) and `[[verifier.collect]]`, `[verifier.environment]` network policy, multi-step tasks, and the subprocess runtime for separate-mode tasks (a container runtime — docker, prime, modal — is required).

## Shortcomings

verifiers does not have parity with Harbor yet, so some features are missing and currently being worked on. The most notable missing features right now are: 
- `no-network` support for sandbox runtimes ([Harbor Docs](https://www.harborframework.com/docs/tasks/network-policy))
- Multi-step tasks ([Harbor Docs](https://www.harborframework.com/docs/tasks/multi-step))
