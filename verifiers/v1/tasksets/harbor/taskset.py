"""Harbor tasksets backed by Harbor Hub packages.

Shared verifiers grade in the agent runtime. Separate verifiers get a fresh runtime on
the same provider, with declared artifacts restored at their original paths. Verifiers
only supports pullable Harbor images unless ``ignore_dockerfile`` is set.
"""

import asyncio
import hashlib
import io
import json
import logging
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from fnmatch import fnmatch
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast

from pydantic import Field

from verifiers.v1.decorators import reward
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import (
    DockerConfig,
    PrimeConfig,
    Runtime,
    RuntimeConfig,
    make_runtime,
)
from verifiers.v1.task import Task, TaskData, TaskResources, TaskTimeout
from verifiers.v1.taskset import Taskset, TasksetConfig
from verifiers.v1.types import StrictBaseModel

logger = logging.getLogger(__name__)

CACHE = Path.home() / ".cache" / "harbor"
HARBOR_INSTALL_HINT = "uv sync --python 3.12 --extra harbor"
PRE_ARTIFACTS = "/tmp/.vf-pre-artifacts.sh"
MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
MAX_ARTIFACT_FILES = 10_000
MAX_ARTIFACT_MANIFEST_BYTES = 4 * 1024 * 1024

if TYPE_CHECKING:
    from harbor.models.task.config import (
        EnvironmentConfig,
        TaskConfig as HarborTaskConfig,
    )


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
    """An artifact path and optional directory-relative exclude patterns."""

    source: str
    exclude: list[str] = []


class VerifierConfig(StrictBaseModel):
    """Configuration for a separate verifier runtime."""

    image: str | None = None
    resources: TaskResources = TaskResources()
    workdir: str | None = None
    fresh_copy: bool = False
    network_access: bool = True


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
    """Host path used to stage ``tests/``; not serialized."""
    verifier_env: dict[str, str] = {}
    """Unresolved Harbor verifier environment variables."""
    verifier: VerifierConfig | None = None
    """Separate verifier configuration; ``None`` means shared mode."""
    artifacts: list[Artifact] = []
    """Artifacts transferred to a separate verifier at their original paths."""


class HarborTask(Task[HarborData]):
    """Stage and run a Harbor verifier."""

    def scoring_runtime(
        self, runtime: Runtime
    ) -> AbstractAsyncContextManager[Runtime] | None:
        if self.data.verifier is None:
            return None
        return self._separate_scoring_runtime(runtime)

    @asynccontextmanager
    async def _separate_scoring_runtime(
        self, runtime: Runtime
    ) -> AsyncIterator[Runtime]:
        verifier_data = self.data.verifier
        assert verifier_data is not None
        config = verifier_runtime_config(
            runtime, verifier_data, self.data.resources, self.data.name
        )
        await self._pre_artifacts(runtime)
        with tempfile.TemporaryDirectory() as temp:
            files, directories, roots = await self._collect_artifacts(
                runtime, Path(temp)
            )
            # No verifier process starts until the agent runtime is confirmed gone.
            await runtime.stop_confirmed()
            verifier = make_runtime(config, name=f"{runtime.name}-verifier")
            try:
                await verifier.start()
                await self._prepare_verifier(verifier, files, directories, roots)
                yield verifier
            finally:
                await verifier.stop()

    async def _prepare_verifier(
        self,
        runtime: Runtime,
        files: list[tuple[str, Path, str]],
        directories: dict[str, str],
        roots: list[str],
    ) -> None:
        await self._stage_tests(runtime)
        if roots:
            await run_checked(
                runtime,
                [
                    "sh",
                    "-c",
                    "set -e; workdir=$1; shift; "
                    'for path do rm -rf -- "$path"; done; '
                    'mkdir -p -- "$workdir"',
                    "sh",
                    runtime.config.workdir,
                    *roots,
                ],
                {},
                "Harbor artifact target cleanup",
            )
        directories = {"/logs/artifacts": "755"} | directories
        await run_checked(
            runtime,
            ["mkdir", "-p", *directories],
            {},
            "Harbor artifact directory restore",
        )
        for path, host_path, _ in files:
            await runtime.write(path, await asyncio.to_thread(host_path.read_bytes))
        # Restore restrictive directory modes last, deepest first, so writes and chmods remain
        # reachable while the tree is materialized.
        mode_entries = [(path, mode) for path, _, mode in files]
        mode_entries += sorted(
            directories.items(),
            key=lambda item: len(PurePosixPath(item[0]).parts),
            reverse=True,
        )
        mode_manifest = f"/tmp/.vf-harbor-modes-{uuid.uuid4().hex}"
        await runtime.write(
            mode_manifest,
            b"".join(f"{mode}\0{path}\0".encode() for path, mode in mode_entries),
        )
        await run_checked(
            runtime,
            [
                "sh",
                "-c",
                'set -e; exec 3< "$1"; rm -f -- "$1"; xargs -0 -n 2 chmod <&3',
                "sh",
                mode_manifest,
            ],
            {},
            "Harbor artifact permission restore",
        )

    async def _stage_tests(self, runtime: Runtime) -> None:
        await runtime.write(
            "/tmp/tests.tgz", make_tar(Path(self.data.task_dir) / "tests")
        )
        await run_checked(
            runtime,
            [
                "sh",
                "-c",
                "rm -rf /logs/verifier /tests && "
                "mkdir -p /logs/verifier /tests && "
                "tar -xzf /tmp/tests.tgz -C /tests",
            ],
            {},
            "Harbor verifier setup",
        )

    @reward(weight=1.0)
    async def solved(self, runtime: Runtime) -> float | dict[str, float]:
        if self.data.verifier is None:
            await self._stage_tests(runtime)
        await run_checked(
            runtime,
            ["test", "-f", "/tests/test.sh"],
            {},
            "Harbor verifier test discovery",
        )
        await runtime.run(
            ["sh", "-c", "cd /tests && bash test.sh"], verifier_env(self.data)
        )
        return await self._read_reward(runtime)

    async def _read_reward(self, runtime: Runtime) -> float | dict[str, float]:
        """Read Harbor rewards without changing shared-mode ``reward.txt`` semantics."""
        if self.data.verifier is not None:
            try:
                data = json.loads(await runtime.read("/logs/verifier/reward.json"))
                if type(data) in (int, float):
                    return float(data)
                if isinstance(data, dict):
                    reward_value = data.get("reward")
                    if type(reward_value) in (int, float):
                        return float(reward_value)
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
        """Run the optional, best-effort artifact capture hook."""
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

    def _artifacts(self, runtime: Runtime) -> list[Artifact]:
        declared = self.data.artifacts
        if not any(a.source.rstrip("/") == "/logs/artifacts" for a in declared):
            declared = [Artifact(source="/logs/artifacts"), *declared]
        workdir = PurePosixPath(runtime.config.workdir)
        artifacts: list[Artifact] = []
        protected = (PurePosixPath("/tests"), PurePosixPath("/logs/verifier"))
        for artifact in declared:
            source = PurePosixPath(artifact.source)
            if ".." in source.parts:
                raise ValueError(
                    f"task {self.data.name!r} has unsafe artifact source "
                    f"{artifact.source!r}"
                )
            if not source.is_absolute():
                source = workdir / source
            source = PurePosixPath(f"/{source.as_posix().lstrip('/')}")
            if source == PurePosixPath("/"):
                raise ValueError(
                    f"task {self.data.name!r} cannot transfer the runtime root"
                )
            if any(
                source == target or source in target.parents or target in source.parents
                for target in protected
            ):
                raise ValueError(
                    f"task {self.data.name!r} artifact {source.as_posix()!r} "
                    "overlaps verifier-owned files"
                )
            existing = [PurePosixPath(entry.source) for entry in artifacts]
            if any(
                source == other or source in other.parents or other in source.parents
                for other in existing
            ):
                continue
            artifacts.append(artifact.model_copy(update={"source": source.as_posix()}))
        return artifacts

    async def _collect_artifacts(
        self, runtime: Runtime, staging: Path
    ) -> tuple[list[tuple[str, Path, str]], dict[str, str], list[str]]:
        """Snapshot bounded regular files for restoration after confirmed teardown."""
        await run_checked(
            runtime,
            ["sh", "-c", "rm -rf /logs/verifier && mkdir -p /logs/verifier"],
            {},
            "Harbor artifact staging setup",
        )
        artifacts = self._artifacts(runtime)
        files: list[tuple[str, Path, str]] = []
        directories: dict[str, str] = {}
        roots: list[str] = []
        total_bytes = 0
        for artifact in artifacts:
            source = artifact.source
            result = await runtime.run(
                [
                    "sh",
                    "-c",
                    'if [ -L "$1" ]; then printf unsupported; '
                    'elif [ ! -e "$1" ]; then printf missing; '
                    'elif [ -f "$1" ]; then mode=$(stat -c %a "$1") || exit; '
                    'printf "file %s" "$mode"; '
                    'elif [ -d "$1" ]; then mode=$(stat -c %a "$1") || exit; '
                    'printf "directory %s" "$mode"; '
                    "else printf unsupported; fi",
                    "sh",
                    source,
                ],
                {},
            )
            if result.exit_code:
                detail = (result.stderr or result.stdout).strip()
                raise SandboxError(
                    f"Harbor artifact probe failed for {source!r}: {detail}"
                )
            kind, _, root_mode = result.stdout.partition(" ")
            if kind == "missing":
                continue
            if kind not in ("file", "directory"):
                raise SandboxError(
                    f"Harbor artifact {source!r} must be a regular file or directory"
                )
            roots.append(source)

            paths: list[tuple[str, bool, str]]
            if kind == "directory":
                directories[source] = root_mode
                manifest = f"/logs/verifier/.vf-harbor-{uuid.uuid4().hex}"
                directory_manifest = f"{manifest}.directories"
                mode_script = (
                    'for path do mode=$(stat -c %a "$path") || exit; '
                    'printf "%s\\000%s\\000" "$mode" "$path"; done'
                )
                listed = await runtime.run(
                    [
                        "sh",
                        "-c",
                        'find "$1" -mindepth 1 ! -type d ! -type f '
                        '-print -quit > "$4" && [ ! -s "$4" ] && '
                        'find "$1" -mindepth 1 -type d '
                        '-exec sh -c "$5" sh {} + > "$3" && '
                        'find "$1" -type f -exec sh -c "$5" sh {} + > "$2"',
                        "sh",
                        source,
                        manifest,
                        directory_manifest,
                        f"{manifest}.bad",
                        mode_script,
                    ],
                    {},
                )
                try:
                    if listed.exit_code:
                        raise SandboxError(
                            f"Harbor artifact directory {source!r} must contain only "
                            "regular files and directories"
                        )
                    raw = await runtime.read_bounded(
                        manifest, MAX_ARTIFACT_MANIFEST_BYTES
                    )
                    directory_raw = await runtime.read_bounded(
                        directory_manifest,
                        MAX_ARTIFACT_MANIFEST_BYTES - len(raw),
                    )
                finally:
                    await runtime.run(
                        [
                            "rm",
                            "-f",
                            manifest,
                            directory_manifest,
                            f"{manifest}.bad",
                        ],
                        {},
                    )
                try:
                    manifests = [
                        (
                            value.rstrip(b"\0").split(b"\0") if value else [],
                            is_directory,
                        )
                        for value, is_directory in (
                            (raw, False),
                            (directory_raw, True),
                        )
                    ]
                    paths = [
                        (path.decode(), is_directory, mode.decode())
                        for values, is_directory in manifests
                        for mode, path in zip(values[::2], values[1::2], strict=True)
                    ]
                except UnicodeDecodeError as exc:
                    raise SandboxError(
                        f"Harbor artifact directory {source!r} has a non-UTF-8 path"
                    ) from exc
            else:
                paths = [(source, False, root_mode)]

            root = PurePosixPath(source)
            selected: list[tuple[PurePosixPath, str]] = []
            for path, is_directory, mode in paths:
                artifact_path = PurePosixPath(path)
                if (
                    not artifact_path.is_absolute()
                    or ".." in artifact_path.parts
                    or not (artifact_path == root or root in artifact_path.parents)
                ):
                    raise SandboxError(
                        f"Harbor artifact directory produced unsafe path {path!r}"
                    )
                if kind == "directory" and artifact.exclude:
                    relative = artifact_path.relative_to(root).as_posix()
                    parts = PurePosixPath(relative).parts
                    # GNU tar excludes are unanchored and also apply to parent directories.
                    candidates = [
                        "/".join(parts[start:]) for start in range(len(parts))
                    ]
                    if any(
                        fnmatch(candidate, pattern)
                        or fnmatch(candidate, f"{pattern}/*")
                        for candidate in candidates
                        for pattern in artifact.exclude
                    ):
                        continue
                if is_directory:
                    directories[artifact_path.as_posix()] = mode
                else:
                    selected.append((artifact_path, mode))

            if len(files) + len(selected) > MAX_ARTIFACT_FILES:
                raise SandboxError(
                    f"Harbor artifacts exceed the {MAX_ARTIFACT_FILES:,} file limit"
                )
            for artifact_path, mode in selected:
                data = await runtime.read_bounded(
                    artifact_path.as_posix(), MAX_ARTIFACT_BYTES - total_bytes
                )
                total_bytes += len(data)
                host_path = staging / str(len(files))
                await asyncio.to_thread(host_path.write_bytes, data)
                files.append((artifact_path.as_posix(), host_path, mode))
        return files, directories, roots


def verifier_runtime_config(
    runtime: Runtime,
    verifier: VerifierConfig,
    task_resources: TaskResources,
    task_name: str | None,
) -> RuntimeConfig:
    """Derive a separate verifier runtime from the agent runtime."""
    config = runtime.config
    if not isinstance(config, (DockerConfig, PrimeConfig)):
        raise ValueError(
            f"task {task_name!r} declares a separate verifier environment, which needs a "
            f"runtime with confirmed teardown (docker or prime), not {config.type!r}"
        )
    updates: dict[str, Any] = {"network_access": verifier.network_access}
    if not verifier.fresh_copy:
        # An explicit verifier environment does not inherit task resource requests.
        # Preserve runtime overrides unless they match the task's value exactly.
        for field in ("cpu", "memory", "gpu", "disk"):
            spec = type(config).model_fields.get(field)
            task_value = getattr(task_resources, field)
            if (
                spec is not None
                and task_value is not None
                and getattr(config, field) == task_value
            ):
                updates[field] = spec.default
    if verifier.image is not None:
        updates["image"] = verifier.image
    updates.update(verifier.resources.model_dump(exclude_none=True))
    if verifier.workdir is not None:
        updates["workdir"] = verifier.workdir
    return cast(RuntimeConfig, config.model_copy(update=updates))


async def run_checked(
    runtime: Runtime, argv: list[str], env: dict[str, str], action: str
) -> None:
    result = await runtime.run(argv, env)
    if result.exit_code:
        detail = (result.stderr or result.stdout).strip()
        raise SandboxError(f"{action} failed: {detail}")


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
            "Pass --env.taskset.ignore-dockerfile to run it on the harness runtime's image instead."
        )
    if require_image:
        raise ValueError(
            f"{task_dir.name}: no [environment].docker_image and require_image=True"
        )
    return None


def parse_resources(env: "EnvironmentConfig", multiplier: float = 1.0) -> TaskResources:
    """Convert Harbor's validated MB resources to Verifiers' GB resources."""
    return TaskResources(
        cpu=env.cpus * multiplier if env.cpus else None,
        memory=env.memory_mb / 1024 * multiplier if env.memory_mb else None,
        gpu=str(env.gpus) if env.gpus else None,
        disk=env.storage_mb / 1024 * multiplier if env.storage_mb else None,
    )


def parse_verifier(
    task_dir: Path, config: "HarborTaskConfig", harbor_config: HarborConfig
) -> dict[str, Any]:
    """Parse Harbor's shared or separate verifier configuration."""
    from harbor.models.task.artifacts import with_convention_entry
    from harbor.models.task.config import NetworkMode, TaskOS
    from harbor.models.task.verifier_mode import (
        VerifierEnvironmentMode,
        resolve_effective_verifier_env_config,
        resolve_task_verifier_mode,
    )

    mode = resolve_task_verifier_mode(config)
    fields: dict[str, Any] = {"verifier_env": dict(config.verifier.env)}
    if mode == VerifierEnvironmentMode.SHARED:
        return fields
    if config.verifier.collect:
        raise ValueError(
            f"{task_dir.name}: [[verifier.collect]] hooks aren't supported (they need "
            "compose sidecars); a separate-verifier task that declares them can't run"
        )
    if config.verifier.user is not None:
        raise ValueError(
            f"{task_dir.name}: [verifier].user isn't supported for separate runtimes"
        )

    environment = resolve_effective_verifier_env_config(config, None)
    if environment is None:
        raise ValueError(f"{task_dir.name}: separate verifier environment is missing")
    explicit_environment = config.verifier.environment is not None
    if (
        explicit_environment
        and environment.docker_image is None
        and not harbor_config.ignore_dockerfile
    ):
        source = (
            " from tests/Dockerfile"
            if (task_dir / "tests" / "Dockerfile").exists()
            else ""
        )
        raise ValueError(
            f"{task_dir.name}: [verifier.environment] has no docker_image, so Harbor "
            f"would build the verifier image{source} — building Dockerfiles isn't "
            "supported, so this task can't run. Pass "
            "--env.taskset.ignore-dockerfile to grade it on the task's image instead."
        )
    if environment.os != TaskOS.LINUX:
        raise ValueError(
            f"{task_dir.name}: separate Harbor verification supports Linux images only"
        )
    unsupported = [
        field
        for field in ("healthcheck", "mcp_servers", "skills_dir", "gpu_types", "tpu")
        if getattr(environment, field)
    ]
    if unsupported:
        raise ValueError(
            f"{task_dir.name}: separate verifier environment fields aren't supported: "
            + ", ".join(unsupported)
        )

    network_mode = config.verifier.network_mode or environment.network_mode
    if (
        network_mode == NetworkMode.ALLOWLIST
        or config.verifier.allowed_hosts
        or environment.allowed_hosts
    ):
        raise ValueError(
            f"{task_dir.name}: verifier network allowlists aren't supported"
        )

    artifacts: list[Artifact] = []
    entries = with_convention_entry(
        config.artifacts, convention_source="/logs/artifacts"
    )
    for entry in entries:
        if entry.service not in (None, "main"):
            raise ValueError(
                f"{task_dir.name}: artifact {entry.source!r} targets compose service "
                f"{entry.service!r}, which isn't supported (no compose sidecars); this "
                "separate-verifier task can't run"
            )
        if entry.destination is not None:
            raise ValueError(f"{task_dir.name}: artifact destinations aren't supported")
        path = PurePosixPath(entry.source)
        if ".." in path.parts or path == PurePosixPath("/"):
            raise ValueError(
                f"{task_dir.name}: unsafe artifact source {entry.source!r}"
            )
        artifacts.append(Artifact(source=entry.source, exclude=entry.exclude or []))

    fields["artifacts"] = artifacts
    fields["verifier"] = VerifierConfig(
        image=environment.docker_image if explicit_environment else None,
        resources=(
            parse_resources(environment, harbor_config.resource_multiplier)
            if explicit_environment
            else TaskResources()
        ),
        workdir=environment.workdir if explicit_environment else None,
        fresh_copy=not explicit_environment,
        network_access=network_mode == NetworkMode.PUBLIC,
    )
    fields["verifier_env"] = dict(environment.env) | dict(config.verifier.env)
    return fields


def parse_task(task_dir: Path, idx: int, harbor_config: HarborConfig) -> HarborData:
    from harbor.models.task.config import TaskConfig as HarborTaskConfig

    config = tomllib.loads((task_dir / "task.toml").read_text())
    parsed = HarborTaskConfig.model_validate(config)
    if parsed.steps:
        raise ValueError(f"{task_dir.name}: Harbor multi-step tasks aren't supported")
    task, meta = config.get("task", {}), config.get("metadata", {})
    authors = [Author(**a) for a in task.get("authors", [])]
    # Older registry entries stored one author in [metadata].
    if not authors and meta.get("author_name"):
        authors = [Author(name=meta["author_name"], email=meta.get("author_email"))]
    if harbor_config.ignore_timeouts:
        harness_timeout = scoring_timeout = None
    else:
        harness_timeout = parsed.agent.timeout_sec
        scoring_timeout = parsed.verifier.timeout_sec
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
        workdir=parsed.environment.workdir,
        timeout=TaskTimeout(
            harness=harness_timeout * harbor_config.timeout_multiplier
            if harness_timeout is not None
            else None,
            scoring=scoring_timeout * harbor_config.timeout_multiplier
            if scoring_timeout is not None
            else None,
        ),
        resources=parse_resources(
            parsed.environment, harbor_config.resource_multiplier
        ),
        keywords=task.get("keywords", []),
        authors=authors,
        difficulty=meta.get("difficulty"),
        category=meta.get("category"),
        tags=meta.get("tags", []),
        task_dir=str(task_dir),
        **parse_verifier(task_dir, parsed, harbor_config),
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
