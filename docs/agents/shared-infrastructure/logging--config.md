### Logging / Config

- `src/shared/python/logging_pkg/logging_config.get_logger(__name__)`
  — canonical logger factory. Don't `import logging; logging.getLogger(...)`
  directly — the shared factory pulls in JSON config, log rotation,
  and fleet-aware filters.
