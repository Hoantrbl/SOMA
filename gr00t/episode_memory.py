"""Episode boundaries for a batch of independent simulation environments."""


def reset_overviews(memory, lengths):
    """Drop stale observations after a reset or a batch size change."""
    if memory is None or len(memory) != len(lengths):
        return dict.fromkeys(range(len(lengths)))
    return {i: None if step == 0 else memory[i] for i, step in enumerate(lengths)}
