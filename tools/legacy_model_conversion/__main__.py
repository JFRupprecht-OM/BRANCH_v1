"""Host entry point; the worker itself is invoked only by the pinned image."""

from .orchestrator import main


if __name__ == "__main__":
    raise SystemExit(main())
