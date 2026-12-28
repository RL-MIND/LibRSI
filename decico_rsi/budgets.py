"""Optional resource ceilings: JSON null means no ceiling, never zero work."""
import math

def ceiling(value):
    if value is None:
        return math.inf
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError('Budget must be positive and finite, or null')
    return value
