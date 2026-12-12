# Adapter boundary

Phase 1 defines the adapter protocols in `engine/ports.py` but installs no model or simulator adapters. Future adapters should implement those protocols and return the provider-neutral schemas. Keep provider-specific configuration, model identifiers, and logs inside the adapter boundary.
