"""Errors raised by the portable model-artifact subsystem."""


class ModelArtifactError(ValueError):
    """A portable artifact, registry record, or cache operation is invalid."""


class ManifestError(ModelArtifactError):
    """The embedded inference-artifact manifest is invalid."""


class RegistryError(ModelArtifactError):
    """The committed private-model registry is invalid or unusable."""


class ArtifactIntegrityError(ModelArtifactError):
    """Artifact bytes disagree with their pinned identity or safe header."""


class FetchError(ModelArtifactError):
    """An explicit private-artifact fetch failed safely."""


class ReleaseValidationError(ModelArtifactError):
    """A non-skipping model release gate is incomplete or failed."""


class SnapshotImportError(ModelArtifactError):
    """A Zenodo model snapshot is malformed or disagrees with the registry."""
