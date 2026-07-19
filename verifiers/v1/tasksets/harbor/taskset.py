"""Harbor tasksets backed by Harbor Hub packages.

The Harbor CLI downloads and caches each task directory. A task's verifier grades in the
runtime the harness edited (shared mode) or — when the task declares
``[verifier].environment_mode = "separate"`` or a ``[verifier.environment]`` table — in a
fresh runtime on the same provider, with ``/logs/artifacts`` and the declared ``artifacts``
transferred at the same absolute paths. A task-root ``pre_artifacts.sh`` (a
Pier/DataCurve convention, not stock Harbor) runs in the agent runtime just before the
transfer — best-effort, separate mode only — to capture the agent's work into
``/logs/artifacts``. The score follows Harbor's read order: a separate verifier's
``/logs/verifier/reward.json`` (its ``reward`` key) first, then
``/logs/verifier/reward.txt``; shared mode reads ``reward.txt`` only.

A pullable ``[environment].docker_image`` becomes ``TaskData.image``. Verifiers does
not build Dockerfile-only environments, so those are rejected unless ``ignore_dockerfile``
deliberately uses the harness runtime image; the same no-build policy rejects a
``[verifier.environment]`` that Harbor would build from ``tests/Dockerfile``. Tasks without
an environment also use that image unless ``require_image`` is set.
"""

import hashlib
import io
import json
import logging
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, cast

from pydantic import Field

from verifiers.v1.decorators import reward
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import Runtime, RuntimeConfig, make_runtime
from verifiers.v1.task import Task, TaskData, TaskResources, TaskTimeout
from verifiers.v1.taskset import Taskset, TasksetConfig
from verifiers.v1.types import StrictBaseModel

logger = logging.getLogger(__name__)

CACHE = Path.home() / ".cache" / "harbor"
HARBOR_INSTALL_HINT = "uv sync --python 3.12 --extra harbor"
ARTIFACTS_TAR = "/tmp/.vf-artifacts.tgz"
PRE_ARTIFACTS = "/tmp/.vf-pre-artifacts.sh"


class HarborConfig(TasksetConfig):
    dataset: str = "harbor/hello-world"
    """A Harbor Hub package id ("org/name" or "org/name@ref"), where ref is a
    tag, integer revision, or sha256 digest. Legacy registries selected with `repo`,
    `registry_path`, or `registry_url` use a bare dataset name ("name" or "name@version")."""
    repo: str | None = None
    """Optional Harbor `--repo` registry selector, e.g. "org/repo@ref"."""
    registry_path: Path | None = None
    """Optional Harbor `--registry-path` selector. Local unless `repo` is also set."""
    registry_url: str | None = None
    """Optional Harbor `--registry-url` selector for a raw registry.json URL."""
    tasks: list[str] | None = None
    """Optional subset of task names to load (None = all)."""
    ignore_timeouts: bool = True
    """Drop each task's declared agent and verifier timeouts so rollouts run
    unbounded (unless run-level `--timeout.*` limits are set). Task timeouts are
    authored against Harbor's runtime and confound model capability with inference
    speed; set False to apply them anyway."""
    timeout_multiplier: float = Field(1.0, gt=0)
    """Scale each task's agent and verifier timeouts. Only applies with
    `ignore_timeouts=False`."""
    resource_multiplier: float = Field(1.0, gt=0)
    """Scale each task's CPU, memory, and disk requests. GPU requests are unchanged."""
    require_image: bool = False
    """For a task with NO declared environment at all (no docker_image, no Dockerfile),
    whether to reject it (True) or run it on the runtime's default image (False). A task
    whose environment is a `Dockerfile` is rejected too (building Dockerfiles isn't
    supported), unless `ignore_dockerfile`."""
    ignore_dockerfile: bool = False
    """Run a task whose environment is only a `Dockerfile` on the harness runtime's image
    instead of rejecting it. The Dockerfile is NOT built, so the task scores against the
    harness image rather than its declared environment — only correct when that image already
    has what the task needs (e.g. you've pointed the runtime at the right image)."""


class Author(StrictBaseModel):
    name: str | None = None
    email: str | None = None


class Artifact(StrictBaseModel):
    """A declared top-level ``artifacts`` entry: a path in the agent runtime, with
    optional per-entry ``exclude`` patterns (applied relative to the artifact's root,
    and to directory artifacts only — Harbor's semantics)."""

    source: str
    exclude: list[str] = []


class VerifierConfig(StrictBaseModel):
    """A task's separate verifier environment, inherited from the underlying Harbor task
    (``[verifier.environment]`` when present, else a fresh copy of ``[environment]``)."""

    image: str | None = None
    """[verifier.environment].docker_image; None = a fresh copy of the task's own image."""
    resources: TaskResources = TaskResources()
    """[verifier.environment] resource requests. A present table replaces the task's
    [environment] wholesale: fields it omits fall back to the runtime default (or a
    cli/toml override), never to the agent task's requests."""
    workdir: str | None = None
    """[verifier.environment].workdir, if declared."""
    fresh_copy: bool = False
    """No [verifier.environment] table: the verifier env is a fresh copy of
    [environment] and does inherit the task's image/resources."""


class HarborData(TaskData):
    """Parsed ``task.toml`` metadata plus the host-side verifier directory.

    Base ``TaskData`` fields hold the prompt, resolved image, timeout, resources,
    name, and description. The remaining fields mirror Harbor metadata.
    """

    keywords: list[str] = []
    authors: list[Author] = []
    difficulty: str | None = None
    category: str | None = None
    tags: list[str] = []
    task_dir: str = Field("", exclude=True)
    """Host path to the task dir; used to stage tests/ to verify, not serialized."""
    verifier_env: dict[str, str] = {}
    """Raw [verifier.env] entries (literals or `${VAR}`/`${VAR:-default}` templates) — plus
    [verifier.environment].env entries in separate mode, which [verifier.env] overrides on
    conflict. Resolved against the host environment at scoring time, like `harbor run` — so a
    verifier that needs judge API keys or configuration actually receives them."""
    verifier: VerifierConfig | None = None
    """The task's separate verifier environment; None grades shared, inside the agent's
    live runtime."""
    artifacts: list[Artifact] = []
    """Top-level `artifacts` entries, transferred into the fresh verifier runtime at the
    same absolute paths in separate mode. Entries targeting a compose sidecar (`service`
    other than main) are rejected at load time — verifiers runs no sidecars."""


class HarborTask(Task[HarborData]):
    """Stage and run Harbor's verifier — in the task's live runtime (shared mode), or in
    a fresh runtime on the same provider (separate mode)."""

    @reward(weight=1.0)
    async def solved(self, runtime: Runtime) -> float | dict[str, float]:
        verifier_data = self.data.verifier
        if verifier_data is None:
            return await self._grade(runtime)
        # TODO: port the separate verifier runtime into a judge env once multi-agent lands.
        verifier = make_runtime(
            verifier_runtime_config(
                runtime, verifier_data, self.data.resources, self.data.name
            )
        )
        try:
            await verifier.start()
            await self._pre_artifacts(runtime)
            await self._transfer_artifacts(runtime, verifier)
            return await self._grade(verifier)
        finally:
            await verifier.stop()

    async def _grade(self, runtime: Runtime) -> float | dict[str, float]:
        await runtime.write(
            "/tmp/tests.tgz", make_tar(Path(self.data.task_dir) / "tests")
        )
        await runtime.run(
            [
                "sh",
                "-c",
                "mkdir -p /logs/verifier && rm -rf /tests && mkdir -p /tests "
                "&& tar -xzf /tmp/tests.tgz -C /tests",
            ],
            {},
        )
        await runtime.run(
            ["sh", "-c", "cd /tests && bash test.sh"], verifier_env(self.data)
        )
        return await self._read_reward(runtime)

    async def _read_reward(self, runtime: Runtime) -> float | dict[str, float]:
        """Harbor's read order: a separate verifier's ``reward.json`` first, then
        ``reward.txt``. A ``reward`` key wins when present; a JSON object of only
        numeric values (Harbor's multi-metric form) becomes keyed rewards. Shared mode
        reads ``reward.txt`` only — shared datasets may write sub-scores to
        ``reward.json`` next to their 0/1 signal."""
        if self.data.verifier is not None:
            try:
                data = json.loads(await runtime.read("/logs/verifier/reward.json"))
                if isinstance(data, dict):
                    if "reward" in data:
                        return float(data["reward"])
                    if data and all(type(v) in (int, float) for v in data.values()):
                        return {key: float(value) for key, value in data.items()}
            except (SandboxError, OSError, TypeError, ValueError):
                pass
        try:
            reward = (await runtime.read("/logs/verifier/reward.txt")).decode().strip()
            return float(reward or 0)
        except (SandboxError, OSError, ValueError):
            return 0.0

    async def _pre_artifacts(self, agent: Runtime) -> None:
        """Run a task-root ``pre_artifacts.sh`` in the agent runtime so it can capture
        the agent's work into ``/logs/artifacts`` before the transfer. Best-effort: a
        nonzero exit warns and continues — ``/logs/artifacts`` is also the agent's own
        publish directory, so whatever exists still transfers; a hook that produced
        nothing just grades the base state."""
        script = Path(self.data.task_dir) / "pre_artifacts.sh"
        if not script.is_file():
            return
        await agent.write(PRE_ARTIFACTS, script.read_bytes())
        result = await agent.run(["bash", PRE_ARTIFACTS], {})
        if result.exit_code != 0:
            logger.warning(
                "%s: pre_artifacts.sh exited %d — grading whatever artifacts exist: %s",
                self.data.name,
                result.exit_code,
                result.stderr.strip(),
            )

    async def _transfer_artifacts(self, agent: Runtime, verifier: Runtime) -> None:
        """Copy ``/logs/artifacts`` and the declared artifacts from the agent runtime into
        the fresh verifier runtime, at the same absolute paths. Plain entries share one
        combined tar; an entry with ``exclude`` patterns gets its own tar so they apply
        relative to the artifact's root, like Harbor's per-artifact download."""
        # The probe and tar run in the agent runtime's workdir — resolve relative
        # sources against it first, so archiving and extraction use one absolute path.
        workdir = PurePosixPath(getattr(agent.info, "workdir", None) or "/")

        def absolute(source: str) -> str:
            return source if source.startswith("/") else str(workdir / source)

        plain = ["/logs/artifacts"] + [
            absolute(artifact.source)
            for artifact in self.data.artifacts
            if not artifact.exclude
        ]
        excluded = [
            Artifact(source=absolute(artifact.source), exclude=artifact.exclude)
            for artifact in self.data.artifacts
            if artifact.exclude
        ]
        probe = await agent.run(
            [
                "sh",
                "-c",
                'for p in "$@"; do if [ -d "$p" ]; then printf "d %s\\n" "$p"; '
                'elif [ -e "$p" ]; then printf "f %s\\n" "$p"; fi; done; exit 0',
                "sh",
                *plain,
                *[artifact.source for artifact in excluded],
            ],
            {},
        )
        # The probe always exits 0 when it runs, so a nonzero exit means the agent
        # runtime couldn't exec at all — fail loudly rather than grade a clean slate.
        if probe.exit_code != 0:
            raise SandboxError(
                f"artifact probe failed in the agent runtime: {probe.stderr.strip()}"
            )
        kinds = {}
        for line in probe.stdout.splitlines():
            kind, _, path = line.partition(" ")
            kinds[path] = kind
        # Excludes on a file artifact are meaningless (Harbor ignores them too), so
        # file sources travel with the plain entries in the combined tar.
        combined = [path for path in plain if path in kinds] + [
            artifact.source
            for artifact in excluded
            if kinds.get(artifact.source) == "f"
        ]
        if combined:
            await self._transfer_tar(
                agent,
                verifier,
                ARTIFACTS_TAR,
                ["tar", "-czf", ARTIFACTS_TAR, "-C", "/"]
                + [path.lstrip("/") for path in combined],
                ["tar", "-xzf", ARTIFACTS_TAR, "-C", "/"],
            )
        for index, artifact in enumerate(
            a for a in excluded if kinds.get(a.source) == "d"
        ):
            tar_path = f"/tmp/.vf-artifact-{index}.tgz"
            await self._transfer_tar(
                agent,
                verifier,
                tar_path,
                [
                    "tar",
                    "-czf",
                    tar_path,
                    *[f"--exclude={pattern}" for pattern in artifact.exclude],
                    "-C",
                    artifact.source,
                    ".",
                ],
                [
                    "sh",
                    "-c",
                    f"mkdir -p {shlex.quote(artifact.source)} "
                    f"&& tar -xzf {shlex.quote(tar_path)} -C {shlex.quote(artifact.source)}",
                ],
            )

    @staticmethod
    async def _transfer_tar(
        agent: Runtime,
        verifier: Runtime,
        tar_path: str,
        create: list[str],
        extract: list[str],
    ) -> None:
        created = await agent.run(create, {})
        if created.exit_code != 0:
            raise SandboxError(
                f"artifact archival failed in the agent runtime: {created.stderr.strip()}"
            )
        await verifier.write(tar_path, await agent.read(tar_path))
        extracted = await verifier.run(extract, {})
        if extracted.exit_code != 0:
            raise SandboxError(
                "artifact extraction failed in the verifier runtime: "
                f"{extracted.stderr.strip()}"
            )


def verifier_runtime_config(
    runtime: Runtime,
    verifier: VerifierConfig,
    task_resources: TaskResources,
    task_name: str | None,
) -> RuntimeConfig:
    """The config for a separate verifier runtime: a fresh copy of the agent runtime's
    resolved config (``runtime.info``), re-pointed at the declared verifier image,
    resources, and workdir."""
    info = runtime.info
    if "image" not in type(info).model_fields:
        raise ValueError(
            f"task {task_name!r} declares a separate verifier environment, which needs a "
            f"container runtime (docker, prime, modal) — the {info.type!r} runtime has none"
        )
    updates: dict[str, Any] = {"id": None}
    if not verifier.fresh_copy:
        # A present [verifier.environment] replaces the task's [environment] wholesale
        # (Harbor), so resources it omits are not inherited from the agent task. A field
        # whose value matches the task's declared resources was task-set — reset it to
        # the runtime default. A mismatch means cli/toml set it; that keeps winning.
        for field in ("cpu", "memory", "gpu", "disk"):
            spec = type(info).model_fields.get(field)
            task_value = getattr(task_resources, field)
            if (
                spec is not None
                and task_value is not None
                and getattr(info, field) == task_value
            ):
                updates[field] = spec.default
    if verifier.image is not None:
        updates["image"] = verifier.image
    updates.update(verifier.resources.model_dump(exclude_none=True))
    if verifier.workdir is not None:
        updates["workdir"] = verifier.workdir
    return cast(RuntimeConfig, info.model_copy(update=updates))


def harbor_cli() -> str:
    scripts_dir = Path(sys.executable).parent
    harbor_bin = shutil.which("harbor", path=str(scripts_dir))
    if harbor_bin is None:
        raise RuntimeError(
            "Harbor tasksets require the Harbor CLI from the `harbor` extra. "
            f"Install it with: `{HARBOR_INSTALL_HINT}`"
        )
    return harbor_bin


def cache_dir(config: HarborConfig) -> Path:
    selector_parts = [config.dataset]
    if config.repo is not None:
        selector_parts.extend(("repo", config.repo))
    if config.registry_path is not None:
        registry_path = (
            config.registry_path
            if config.repo is not None
            else config.registry_path.expanduser().resolve()
        )
        selector_parts.extend(("registry_path", str(registry_path)))
    if config.registry_url is not None:
        selector_parts.extend(("registry_url", config.registry_url))

    name = config.dataset.replace("/", "_").replace("@", "_")
    if len(selector_parts) > 1:
        digest = hashlib.sha256("\0".join(selector_parts).encode()).hexdigest()[:12]
        name = f"{name}_{digest}"
    return CACHE / name


def download_command(config: HarborConfig, output_dir: Path) -> list[str]:
    command = [
        harbor_cli(),
        "download",
        config.dataset,
        "--export",
        "-o",
        str(output_dir),
    ]
    if config.repo is not None:
        command.extend(["--repo", config.repo])
    if config.registry_path is not None:
        registry_path = (
            config.registry_path
            if config.repo is not None
            else config.registry_path.expanduser()
        )
        command.extend(["--registry-path", str(registry_path)])
    if config.registry_url is not None:
        command.extend(["--registry-url", config.registry_url])
    return command


def dataset_dir(config: HarborConfig) -> Path:
    """Download/cache a Hub or legacy-registry package selected by the config."""
    out = cache_dir(config)
    if out.is_dir():
        return out

    CACHE.mkdir(parents=True, exist_ok=True)
    # Publish only a complete CLI export to the cache.
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        export_dir = Path(temp) / "export"
        command = download_command(config, export_dir)
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            message = (
                f"Harbor download failed for {config.dataset!r} with exit code "
                f"{exc.returncode}"
            )
            outputs = [
                output.strip()
                for output in (exc.stdout, exc.stderr)
                if isinstance(output, str) and output.strip()
            ]
            if output := "\n".join(outputs):
                message = f"{message}:\n{output}"
            raise RuntimeError(message) from exc
        try:
            export_dir.rename(out)
        except OSError:
            if out.is_dir():
                return out
            raise
    return out


def resolve_image(
    task_dir: Path,
    config: dict,
    require_image: bool,
    ignore_dockerfile: bool = False,
) -> str | None:
    """Choose a pullable image without silently ignoring a declared Dockerfile.

    ``None`` tells the runtime to keep the harness image. That is the intended
    fallback for tasks with no environment, but would score a Dockerfile task in
    the wrong environment unless the user explicitly opts in.
    """
    declared = config.get("environment", {}).get("docker_image")
    if declared:
        return declared
    if (task_dir / "environment" / "Dockerfile").exists():
        if ignore_dockerfile:
            return None
        raise ValueError(
            f"{task_dir.name}: environment is a Dockerfile, not a pullable "
            "[environment].docker_image — building Dockerfiles isn't supported, so this "
            "task can't run (it would otherwise score against the wrong default image). "
            "Pass --taskset.ignore-dockerfile to run it on the harness runtime's image instead."
        )
    if require_image:
        raise ValueError(
            f"{task_dir.name}: no [environment].docker_image and require_image=True"
        )
    return None


def size_to_mb(size: str | int | float) -> float:
    """A Harbor size in MB, from either schema: current integer-MB fields or the
    legacy schema-1.0 size strings ("8G", "512M", "64K")."""
    if not isinstance(size, str):
        return float(size)
    scale = {"G": 1024.0, "M": 1.0, "K": 1 / 1024}.get(size.strip().upper()[-1:])
    if scale is None:
        raise ValueError(
            f"invalid Harbor size {size!r}: expected a number of MB or a "
            "'<number>[G|M|K]' string"
        )
    return float(size.strip()[:-1]) * scale


def parse_resources(env: dict, multiplier: float = 1.0) -> TaskResources:
    # Harbor's current schema reports memory/storage as integer-MB fields; the
    # legacy schema 1.0 used size strings under `memory`/`storage`, which Harbor
    # still migrates (datasets like senior-swe-bench are authored against it).
    # TaskResources stores GB. A zero GPU count means no GPU request rather than
    # the string "0".
    memory = env.get("memory_mb") or env.get("memory")
    disk = env.get("storage_mb") or env.get("storage")
    return TaskResources(
        cpu=env["cpus"] * multiplier if env.get("cpus") else None,
        memory=size_to_mb(memory) / 1024 * multiplier if memory else None,
        gpu=str(env["gpus"]) if env.get("gpus") else None,
        disk=size_to_mb(disk) / 1024 * multiplier if disk else None,
    )


def _declares_network_policy(section: dict) -> bool:
    """Whether a task.toml section restricts the network (baseline or phase override)."""
    return bool(
        section.get("allowed_hosts")
        or section.get("network_mode") not in (None, "public")
        or section.get("allow_internet") is False
    )


def parse_verifier(
    task_dir: Path, config: dict, harbor_config: HarborConfig
) -> dict[str, Any]:
    """HarborData fields for Harbor's shared/separate verifier modes.

    Mode resolution mirrors Harbor: an explicit ``[verifier].environment_mode`` wins, a
    ``[verifier.environment]`` table implies ``"separate"``, otherwise the verifier is
    shared. A separate verifier without ``[verifier.environment]`` is a fresh copy of the
    task's ``[environment]`` (no ``image`` override)."""
    verifier = config.get("verifier", {})
    env = verifier.get("environment")
    mode = verifier.get("environment_mode")
    if mode not in (None, "shared", "separate"):
        raise ValueError(
            f"{task_dir.name}: invalid [verifier].environment_mode {mode!r} "
            "(expected 'shared' or 'separate')"
        )
    if mode == "shared" and env is not None:
        raise ValueError(
            f"{task_dir.name}: [verifier.environment] requires a separate verifier "
            '(environment_mode = "separate", or no explicit mode, which it implies)'
        )
    fields: dict[str, Any] = {"verifier_env": verifier.get("env", {})}
    if mode != "separate" and env is None:
        return fields
    if verifier.get("collect"):
        # Collect hooks snapshot compose-service state into artifacts. Verifiers runs
        # single-container tasks, so a separate verifier that needs them can't be
        # graded faithfully — fail fast instead of silently grading without evidence.
        raise ValueError(
            f"{task_dir.name}: [[verifier.collect]] hooks aren't supported (they need "
            "compose sidecars); a separate-verifier task that declares them can't run"
        )
    if _declares_network_policy(verifier) or _declares_network_policy(env or {}):
        # Not rejected: the verifier is trusted code grading a finished rollout, and
        # datasets like DeepSWE declare allow_internet=false uniformly without their
        # graders depending on it. Surface it instead of silently ignoring it.
        logger.warning(
            "%s: [verifier]/[verifier.environment] declares a network policy, which "
            "isn't enforced — the verifier grades with the runtime's default network",
            task_dir.name,
        )
    artifacts: list[Artifact] = []
    for entry in config.get("artifacts", []):
        if isinstance(entry, str):
            artifacts.append(Artifact(source=entry))
            continue
        source, service = entry.get("source"), entry.get("service")
        if service not in (None, "main"):
            # Sidecar artifacts are pulled from a compose service's filesystem, which
            # verifiers doesn't run — fail fast instead of grading without evidence.
            raise ValueError(
                f"{task_dir.name}: artifact {source!r} targets compose service "
                f"{service!r}, which isn't supported (no compose sidecars); this "
                "separate-verifier task can't run"
            )
        artifacts.append(Artifact(source=source, exclude=entry.get("exclude", [])))
    fields["artifacts"] = artifacts
    verifier_config = VerifierConfig(fresh_copy=True)
    if env is not None:
        image = env.get("docker_image")
        if image is None and not harbor_config.ignore_dockerfile:
            # An explicit verifier env without docker_image: Harbor builds the verifier
            # image (from tests/Dockerfile, or fails without one). Verifiers never
            # builds images, so reject unless the task's image is explicitly accepted.
            source = (
                " from tests/Dockerfile"
                if (task_dir / "tests" / "Dockerfile").exists()
                else ""
            )
            raise ValueError(
                f"{task_dir.name}: [verifier.environment] has no docker_image, so Harbor "
                f"would build the verifier image{source} — building Dockerfiles isn't "
                "supported, so this task can't run. Pass --taskset.ignore-dockerfile to "
                "grade it on the task's image instead."
            )
        verifier_config = VerifierConfig(
            image=image,
            resources=parse_resources(env, harbor_config.resource_multiplier),
            workdir=env.get("workdir"),
        )
        # [verifier.environment].env reaches test.sh too; [verifier.env] wins on conflict.
        fields["verifier_env"] = {**env.get("env", {}), **fields["verifier_env"]}
    fields["verifier"] = verifier_config
    return fields


def parse_task(task_dir: Path, idx: int, harbor_config: HarborConfig) -> HarborData:
    config = tomllib.loads((task_dir / "task.toml").read_text())
    task, meta = config.get("task", {}), config.get("metadata", {})
    authors = [Author(**a) for a in task.get("authors", [])]
    # Older registry entries stored one author in [metadata].
    if not authors and meta.get("author_name"):
        authors = [Author(name=meta["author_name"], email=meta.get("author_email"))]
    if harbor_config.ignore_timeouts:
        harness_timeout = scoring_timeout = None
    else:
        harness_timeout = config.get("agent", {}).get("timeout_sec")
        scoring_timeout = config.get("verifier", {}).get("timeout_sec")
    return HarborData(
        idx=idx,
        name=task.get("name") or task_dir.name,
        description=task.get("description"),
        prompt=(task_dir / "instruction.md").read_text().strip(),
        image=resolve_image(
            task_dir,
            config,
            harbor_config.require_image,
            harbor_config.ignore_dockerfile,
        ),
        timeout=TaskTimeout(
            harness=harness_timeout * harbor_config.timeout_multiplier
            if harness_timeout is not None
            else None,
            scoring=scoring_timeout * harbor_config.timeout_multiplier
            if scoring_timeout is not None
            else None,
        ),
        resources=parse_resources(
            config.get("environment", {}), harbor_config.resource_multiplier
        ),
        keywords=task.get("keywords", []),
        authors=authors,
        difficulty=meta.get("difficulty"),
        category=meta.get("category"),
        tags=meta.get("tags", []),
        task_dir=str(task_dir),
        **parse_verifier(task_dir, config, harbor_config),
    )


def verifier_env(task: HarborData) -> dict[str, str]:
    """Resolve templates at scoring time so host secrets are never serialized."""
    if not task.verifier_env:
        return {}

    # Harbor is an optional dependency, so importing this module must still work
    # for users who do not install the Harbor extra.
    from harbor.utils.env import resolve_env_vars

    return resolve_env_vars(task.verifier_env)


# Downloaded test directories are immutable. Cache only the latest archive to
# bound memory while reusing it across rollouts of the current task.
@lru_cache(maxsize=1)
def make_tar(directory: Path) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for item in sorted(directory.iterdir()):
            tar.add(item, arcname=item.name)
    return buffer.getvalue()


class HarborTaskset(Taskset[HarborTask, HarborConfig]):
    def load(self) -> Iterator[HarborTask]:
        root = dataset_dir(self.config)
        task_dirs = [
            toml_path.parent
            for toml_path in sorted(root.rglob("task.toml"))
            if (toml_path.parent / "instruction.md").is_file()
            and (
                self.config.tasks is None or toml_path.parent.name in self.config.tasks
            )
        ]
        if not task_dirs:
            raise ValueError(f"no harbor tasks found in {root}")
        for idx, task_dir in enumerate(task_dirs):
            yield HarborTask(parse_task(task_dir, idx, self.config), self.config.task)
