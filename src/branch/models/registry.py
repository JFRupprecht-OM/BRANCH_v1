"""Strict committed registry for private portable inference artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence, Union
from urllib.parse import urlsplit

from branch.locations import resource_path

from .artifact import ArtifactExpectation
from .errors import RegistryError

PathLike = Union[str, Path]
REGISTRY_SCHEMA = "branch.model-registry/v1"

_TOP_FIELDS = frozenset({"schema_version", "artifacts"})
_ENTRY_FIELDS = frozenset(
    {
        "artifact_id",
        "artifact_version",
        "module",
        "role",
        "architecture_profile",
        "allowed_use",
        "lifecycle",
        "production_alias",
        "release_record",
        "release_record_sha256",
        "url",
        "allowed_redirect_hosts",
        "byte_size",
        "sha256",
        "manifest_sha256",
        "release_authorization_id",
        "retained_source_archive_id",
        "validation_run_manifest_id",
    }
)
_LIFECYCLE_FIELDS = frozenset(
    {
        "converted",
        "conversion_validated",
        "registered",
        "disabled",
        "scientifically_promoted",
    }
)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9._-]{2,127}$")
_VERSION = re.compile(r"^[1-9][0-9]*(?:\.[0-9]+){0,2}$")
_HOST = re.compile(r"^[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?$")


@dataclass(frozen=True)
class RegistryEntry:
    artifact_id: str
    artifact_version: str
    module: str
    role: str
    architecture_profile: str
    allowed_use: str
    converted: bool
    conversion_validated: bool
    registered: bool
    disabled: bool
    scientifically_promoted: bool
    production_alias: Optional[str]
    release_record: Optional[str]
    release_record_sha256: Optional[str]
    url: Optional[str]
    allowed_redirect_hosts: tuple[str, ...]
    byte_size: int
    sha256: str
    manifest_sha256: str
    release_authorization_id: Optional[str]
    retained_source_archive_id: Optional[str]
    validation_run_manifest_id: Optional[str]

    @property
    def expectation(self) -> ArtifactExpectation:
        return ArtifactExpectation(
            artifact_id=self.artifact_id,
            artifact_version=self.artifact_version,
            module=self.module,
            role=self.role,
            architecture_profile=self.architecture_profile,
            byte_size=self.byte_size,
            sha256=self.sha256,
            manifest_sha256=self.manifest_sha256,
        )


@dataclass(frozen=True)
class ModelRegistry:
    path: Path
    entries: tuple[RegistryEntry, ...]

    def get(self, artifact_id_or_alias: str) -> RegistryEntry:
        matches = [
            entry
            for entry in self.entries
            if entry.artifact_id == artifact_id_or_alias
            or entry.production_alias == artifact_id_or_alias
        ]
        if not matches:
            identifiers = [entry.artifact_id for entry in self.entries]
            identifiers.extend(
                entry.production_alias
                for entry in self.entries
                if entry.production_alias is not None
            )
            choices = ", ".join(sorted(identifiers)) or "none"
            raise RegistryError(
                f"Unknown registry artifact or alias {artifact_id_or_alias!r}; "
                f"available identifiers: {choices}"
            )
        return matches[0]


def default_registry_path() -> Path:
    """``config/model_registry.json`` in a checkout; the packaged copy otherwise.

    Release records are resolved beside the registry, so they are found in
    either place without further logic.
    """
    return resource_path("model_registry.json")


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise RegistryError(f"{label} must be an object with string keys")
    return value


def _exact(value: Mapping[str, Any], fields: frozenset[str], label: str) -> None:
    missing = fields - set(value)
    unknown = set(value) - fields
    if missing:
        raise RegistryError(f"{label} is missing field(s): {', '.join(sorted(missing))}")
    if unknown:
        raise RegistryError(f"{label} has unknown field(s): {', '.join(sorted(unknown))}")


def _text(value: Any, label: str, *, optional: bool = False) -> Optional[str]:
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value or value != value.strip() or "\x00" in value:
        raise RegistryError(f"{label} must be a non-empty, trimmed string")
    return value


def _identifier(value: Any, label: str, *, optional: bool = False) -> Optional[str]:
    result = _text(value, label, optional=optional)
    if result is None:
        return None
    if not _IDENTIFIER.fullmatch(result):
        raise RegistryError(f"{label} must be a lowercase portable identifier")
    return result


def _digest(value: Any, label: str) -> str:
    result = _text(value, label)
    if not _HEX64.fullmatch(result):
        raise RegistryError(f"{label} must be a lowercase SHA-256 digest")
    return result


def _parse_url(value: Any, hosts: Sequence[str], label: str) -> Optional[str]:
    if value is None:
        return None
    url = _text(value, label)
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise RegistryError(
            f"{label} must be an HTTPS URL without credentials, query, or fragment"
        )
    if parsed.hostname.lower() not in hosts:
        raise RegistryError(f"{label} host must appear in allowed_redirect_hosts")
    return url


def _parse_entry(raw: Any, index: int) -> RegistryEntry:
    label = f"registry.artifacts[{index}]"
    value = _object(raw, label)
    _exact(value, _ENTRY_FIELDS, label)
    artifact_id = _identifier(value["artifact_id"], f"{label}.artifact_id")
    artifact_version = _text(value["artifact_version"], f"{label}.artifact_version")
    if not _VERSION.fullmatch(artifact_version):
        raise RegistryError(f"{label}.artifact_version must be a numeric semantic version")
    module = _text(value["module"], f"{label}.module")
    if module not in ("branch.seg", "branch.bud", "branch.age"):
        raise RegistryError(f"{label}.module is unsupported")
    role = _identifier(value["role"], f"{label}.role")
    architecture_profile = _identifier(
        value["architecture_profile"], f"{label}.architecture_profile"
    )
    allowed_use = _text(value["allowed_use"], f"{label}.allowed_use")
    lifecycle = _object(value["lifecycle"], f"{label}.lifecycle")
    _exact(lifecycle, _LIFECYCLE_FIELDS, f"{label}.lifecycle")
    if any(type(lifecycle[field]) is not bool for field in _LIFECYCLE_FIELDS):
        raise RegistryError(f"{label}.lifecycle fields must be booleans")
    converted = lifecycle["converted"]
    conversion_validated = lifecycle["conversion_validated"]
    registered = lifecycle["registered"]
    disabled = lifecycle["disabled"]
    scientifically_promoted = lifecycle["scientifically_promoted"]
    if conversion_validated and not converted:
        raise RegistryError(f"{label} cannot be conversion-validated before conversion")
    if registered and not conversion_validated:
        raise RegistryError(f"{label} cannot be registered before conversion validation")
    if scientifically_promoted and not registered:
        raise RegistryError(f"{label} cannot be scientifically promoted before registration")
    alias = _identifier(value["production_alias"], f"{label}.production_alias", optional=True)
    if scientifically_promoted != (alias is not None):
        raise RegistryError(
            f"{label}.production_alias must be null unless scientifically_promoted=true"
        )
    release_record = _text(
        value["release_record"],
        f"{label}.release_record",
        optional=True,
    )
    release_record_sha256 = value["release_record_sha256"]
    if release_record_sha256 is not None:
        release_record_sha256 = _digest(
            release_record_sha256,
            f"{label}.release_record_sha256",
        )
    if scientifically_promoted != (
        release_record is not None and release_record_sha256 is not None
    ):
        raise RegistryError(
            f"{label}.release_record and release_record_sha256 are required only for "
            "scientifically promoted artifacts"
        )
    if release_record is not None:
        if (
            "\\" in release_record
            or release_record.startswith("/")
            or not release_record.endswith(".json")
            or any(part in ("", ".", "..") for part in release_record.split("/"))
        ):
            raise RegistryError(
                f"{label}.release_record must be a safe relative JSON path"
            )
    hosts_raw = value["allowed_redirect_hosts"]
    if not isinstance(hosts_raw, list):
        raise RegistryError(f"{label}.allowed_redirect_hosts must be a list")
    hosts = []
    for host_index, host_raw in enumerate(hosts_raw):
        host = _text(host_raw, f"{label}.allowed_redirect_hosts[{host_index}]").lower()
        if not _HOST.fullmatch(host):
            raise RegistryError(f"{label}.allowed_redirect_hosts contains malformed host {host!r}")
        hosts.append(host)
    if len(hosts) != len(set(hosts)):
        raise RegistryError(f"{label}.allowed_redirect_hosts contains duplicates")
    url = _parse_url(value["url"], hosts, f"{label}.url")
    if not registered and (url is not None or hosts):
        raise RegistryError(f"{label} must not expose a usable URL before registration")
    if url is None and hosts:
        raise RegistryError(
            f"{label}.allowed_redirect_hosts must be empty when url is null"
        )
    byte_size = value["byte_size"]
    if type(byte_size) is not int or byte_size <= 0:
        raise RegistryError(f"{label}.byte_size must be a positive integer")
    sha256 = _digest(value["sha256"], f"{label}.sha256")
    embedded_digest = _digest(value["manifest_sha256"], f"{label}.manifest_sha256")
    release = _identifier(
        value["release_authorization_id"],
        f"{label}.release_authorization_id",
        optional=True,
    )
    retained = _identifier(
        value["retained_source_archive_id"],
        f"{label}.retained_source_archive_id",
        optional=True,
    )
    validation = _identifier(
        value["validation_run_manifest_id"],
        f"{label}.validation_run_manifest_id",
        optional=True,
    )
    if registered and any(item is None for item in (release, retained, validation)):
        raise RegistryError(
            f"{label} requires release authorization, retained source, and validation references"
        )
    if converted and retained is None:
        raise RegistryError(f"{label} requires retained_source_archive_id once converted")
    return RegistryEntry(
        artifact_id=artifact_id,
        artifact_version=artifact_version,
        module=module,
        role=role,
        architecture_profile=architecture_profile,
        allowed_use=allowed_use,
        converted=converted,
        conversion_validated=conversion_validated,
        registered=registered,
        disabled=disabled,
        scientifically_promoted=scientifically_promoted,
        production_alias=alias,
        release_record=release_record,
        release_record_sha256=release_record_sha256,
        url=url,
        allowed_redirect_hosts=tuple(hosts),
        byte_size=byte_size,
        sha256=sha256,
        manifest_sha256=embedded_digest,
        release_authorization_id=release,
        retained_source_archive_id=retained,
        validation_run_manifest_id=validation,
    )


def load_registry(path: Optional[PathLike] = None) -> ModelRegistry:
    target = Path(path).expanduser().resolve() if path else default_registry_path().resolve()
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise RegistryError(f"Model registry was not found: {target}") from exc

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise RegistryError(f"Model registry contains duplicate key {key!r}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise RegistryError(f"Model registry contains forbidden constant {value}")

    try:
        payload = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)
    except RegistryError:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RegistryError(f"Model registry {target} is invalid UTF-8 JSON: {exc}") from exc
    value = _object(payload, "registry")
    _exact(value, _TOP_FIELDS, "registry")
    if value["schema_version"] != REGISTRY_SCHEMA:
        raise RegistryError(
            f"Unsupported model registry schema {value['schema_version']!r}; expected {REGISTRY_SCHEMA!r}"
        )
    raw_entries = value["artifacts"]
    if not isinstance(raw_entries, list):
        raise RegistryError("registry.artifacts must be a list")
    entries = tuple(_parse_entry(raw, index) for index, raw in enumerate(raw_entries))
    identifiers = [entry.artifact_id for entry in entries]
    if len(identifiers) != len(set(identifiers)):
        raise RegistryError("Model registry contains duplicate artifact IDs")
    aliases = [
        entry.production_alias for entry in entries if entry.production_alias is not None
    ]
    if len(aliases) != len(set(aliases)):
        raise RegistryError("Model registry contains duplicate production aliases")
    if set(identifiers) & set(aliases):
        raise RegistryError(
            "Model registry production aliases must not collide with artifact IDs"
        )
    return ModelRegistry(path=target, entries=entries)
