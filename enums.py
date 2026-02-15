from enum import StrEnum, auto


class Carrier(StrEnum):
    """Energy carriers."""
    AC = auto()
    DC = auto()
    HEAT = auto()
    HYDROGEN = auto()
