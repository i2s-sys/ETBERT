import numpy as np
from .best_map import bestMap


def ACC_Lei(gnd, res):
    """
    Get the ACC score for a clustering result
    
    Parameters:
    gnd: ground truth labels
    res: clustering result labels
    
    Returns:
    ACC: clustering accuracy
    """
    res = bestMap(gnd, res)
    ACC = np.sum(gnd == res) / len(gnd)
    return ACC
