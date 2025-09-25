from .mutual_info import MutualInfo


def NMI_max_lei(L1, L2):
    """
    Get mutual information divided by max(H1,H2) version
    
    Parameters:
    L1: first label vector
    L2: second label vector
    
    Returns:
    NMI_max: normalized mutual information using max normalization
    """
    return MutualInfo(L1, L2)
