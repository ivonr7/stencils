import numba as nb
import numpy as np
# Author: Isaac von Riedemann
# 2026-08-26
# Example Functions of Cellular Automata with Numba Stencil


##  Game of Life
@nb.stencil()
def b3s23(window):
    """
    Conway Game of Life RuleSet
    if cell is dead and 3 neighbours are alive cell is alive
    if cell is alive and it does not have 2|3 neighbours it dies
    """
    population = (
        window[-1, 0]
        + window[-1, -1]
        + window[-1, 1]
        + window[1, 0]
        + window[1, 1]
        + window[1, -1]
        + window[0, 1]
        + window[0, -1]
    )

    if window[0, 0] == 1:
        if population != 2 and population != 3:
            return 0
    if population == 3:
        return 1
    return 0


@nb.stencil()
def b2d(window):
    """
    Seeds RuleSet
    if cell is alive it dies
    if a dead cell has 2 neighbours it becomes alive
    """
    population = (
        window[-1, 0]
        + window[-1, -1]
        + window[-1, 1]
        + window[1, 0]
        + window[1, 1]
        + window[1, -1]
        + window[0, 1]
        + window[0, -1]
    )
    if window[0, 0] == 0:
        if population == 2:
            return 1
    return 0


@nb.njit(parallel=True)
def gol(arr, method: str = "conway"):
    """
    Run 1 Iteration of
    Conways Game of Life using either Seed or Conway Ruleset
    if neither return -1
    """
    if method == "conway":
        return b3s23(arr)
    elif method == "seeds":
        return b2d(arr)
    else:
        return -1


## Watershed
