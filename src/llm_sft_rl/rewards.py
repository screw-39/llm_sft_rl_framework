from __future__ import annotations


def length_reward(text: str, target_min_chars: int, target_max_chars: int) -> float:
    """Simple smoke-test reward: prefer non-empty responses inside a length band."""
    length = len(text.strip())
    if target_min_chars <= length <= target_max_chars:
        return 1.0
    if length == 0:
        return -1.0
    if length < target_min_chars:
        return length / max(target_min_chars, 1)
    return max(0.0, 1.0 - ((length - target_max_chars) / max(target_max_chars, 1)))
