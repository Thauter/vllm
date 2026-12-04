"""Check candidate destination names against the supplied checkpoint index."""
def check_checkpoint_names(names, checkpoint_names):
    if not isinstance(checkpoint_names, (set, frozenset)):
        raise TypeError("checkpoint names must be an explicit set")
    missing = sorted(set(names) - checkpoint_names)
    if missing:
        raise ValueError(f"checkpoint is missing candidate name(s): {missing[:8]}")
    return True
