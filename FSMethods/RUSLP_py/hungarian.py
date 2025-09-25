import numpy as np


def hungarian(A):
    """
    Solve the Assignment problem using the Hungarian method.
    
    Parameters:
    A: a square cost matrix
    
    Returns:
    C: the optimal assignment
    T: the cost of the optimal assignment
    """
    A = np.array(A)
    m, n = A.shape
    
    if m != n:
        raise ValueError('Cost matrix must be square!')
    
    # Save original cost matrix
    orig = A.copy()
    
    # Reduce matrix
    A = hminired(A)
    
    # Do an initial assignment
    A, C, U = hminiass(A)
    
    # Repeat while we have unassigned rows
    while U[n]:
        # Start with no path, no unchecked zeros, and no unexplored rows
        LR = np.zeros(n, dtype=int)
        LC = np.zeros(n, dtype=int)
        CH = np.zeros(n, dtype=int)
        RH = np.zeros(n + 1, dtype=int)
        RH[n] = -1
        
        # No labelled columns
        SLC = []
        
        # Start path in first unassigned row
        r = int(U[n])
        # Mark row with end-of-path label
        LR[r] = -1
        # Insert row first in labelled row set
        SLR = [r]
        
        # Repeat until we manage to find an assignable zero
        while True:
            # If there are free zeros in row r
            if A[r, n] != 0:
                # Get column of first free zero
                l = int(-A[r, n])
                
                # If there are more free zeros in row r and row r is not yet marked as unexplored
                if A[r, l] != 0 and RH[r] == 0:
                    # Insert row r first in unexplored list
                    RH[r] = RH[n]
                    RH[n] = r
                    
                    # Mark in which column the next unexplored zero in this row is
                    CH[r] = int(-A[r, l])
            else:
                # If all rows are explored
                if RH[n] <= 0:
                    # Reduce matrix
                    A, CH, RH = hmreduce(A, CH, RH, LC, LR, SLC, SLR)
                
                # Re-start with first unexplored row
                r = int(RH[n])
                # Get column of next free zero in row r
                l = int(CH[r])
                # Advance "column of next free zero"
                CH[r] = int(-A[r, l])
                # If this zero is last in the list
                if A[r, l] == 0:
                    # Remove row r from unexplored list
                    RH[n] = RH[r]
                    RH[r] = 0
            
            # While the column l is labelled, i.e. in path
            while LC[l] != 0:
                # If row r is explored
                if RH[r] == 0:
                    # If all rows are explored
                    if RH[n] <= 0:
                        # Reduce cost matrix
                        A, CH, RH = hmreduce(A, CH, RH, LC, LR, SLC, SLR)
                    
                    # Re-start with first unexplored row
                    r = int(RH[n])
                
                # Get column of next free zero in row r
                l = int(CH[r])
                
                # Advance "column of next free zero"
                CH[r] = int(-A[r, l])
                
                # If this zero is last in list
                if A[r, l] == 0:
                    # Remove row r from unexplored list
                    RH[n] = RH[r]
                    RH[r] = 0
            
            # If the column found is unassigned
            if C[l] == 0:
                # Flip all zeros along the path in LR, LC
                A, C, U = hmflip(A, C, LC, LR, U, l, r)
                # Exit to continue with next unassigned row
                break
            else:
                # Add zero to path
                
                # Label column l with row r
                LC[l] = r
                
                # Add l to the set of labelled columns
                SLC.append(l)
                
                # Continue with the row assigned to column l
                r = int(C[l])
                
                # Label row r with column l
                LR[r] = l
                
                # Add r to the set of labelled rows
                SLR.append(r)
    
    # Calculate the total cost
    T = np.sum(orig[np.arange(len(C)), C])
    
    return C, T


def hminired(A):
    """Initial reduction of cost matrix for the Hungarian method"""
    m, n = A.shape
    
    # Subtract column-minimum values from each column
    colMin = np.min(A, axis=0)
    A = A - colMin[np.newaxis, :]
    
    # Subtract row-minimum values from each row
    rowMin = np.min(A, axis=1)
    A = A - rowMin[:, np.newaxis]
    
    # Get positions of all zeros
    i, j = np.where(A == 0)
    
    # Extend A to give room for row zero list header column
    A_extended = np.zeros((m, n + 1))
    A_extended[:, :n] = A
    
    for k in range(m):
        # Get all columns in this row
        cols = j[i == k]
        if len(cols) > 0:
            # Insert pointers in matrix
            A_extended[k, n] = -cols[0] if len(cols) > 0 else 0
            for idx, col in enumerate(cols):
                if idx < len(cols) - 1:
                    A_extended[k, col] = -cols[idx + 1]
                else:
                    A_extended[k, col] = 0
    
    return A_extended


def hminiass(A):
    """Initial assignment of the Hungarian method"""
    m, n = A.shape
    n = n - 1  # Remove header column
    
    # Initialize return vectors
    C = np.zeros(n, dtype=int)
    U = np.zeros(n + 1, dtype=int)
    
    # Initialize last/next zero "pointers"
    LZ = np.zeros(n, dtype=int)
    NZ = np.zeros(n, dtype=int)
    
    for i in range(m):
        # Set j to first unassigned zero in row i
        lj = n
        j = int(-A[i, lj])
        
        # Repeat until we have no more zeros (j==0) or we find a zero in an unassigned column (c[j]==0)
        while j != 0 and C[j] != 0:
            # Advance lj and j in zero list
            lj = j
            j = int(-A[i, lj])
        
        if j != 0:
            # We found a zero in an unassigned column
            
            # Assign row i to column j
            C[j] = i
            
            # Remove A[i,j] from unassigned zero list
            A[i, lj] = A[i, j]
            
            # Update next/last unassigned zero pointers
            NZ[i] = int(-A[i, j])
            LZ[i] = lj
            
            # Indicate A[i,j] is an assigned zero
            A[i, j] = 0
        else:
            # We found no zero in an unassigned column
            # Check all zeros in this row
            
            lj = n
            j = int(-A[i, lj])
            
            # Check all zeros in this row for a suitable zero in another row
            while j != 0:
                # Check the row assigned to this column
                r = C[j]
                
                # Pick up last/next pointers
                lm = LZ[r]
                m = NZ[r]
                
                # Check all unchecked zeros in free list of this row
                while m != 0:
                    # Stop if we find an unassigned column
                    if C[m] == 0:
                        break
                    
                    # Advance one step in list
                    lm = m
                    m = int(-A[r, lm])
                
                if m == 0:
                    # We failed on row r. Continue with next zero on row i
                    lj = j
                    j = int(-A[i, lj])
                else:
                    # We found a zero in an unassigned column
                    
                    # Replace zero at (r,m) in unassigned list with zero at (r,j)
                    A[r, lm] = -j
                    A[r, j] = A[r, m]
                    
                    # Update last/next pointers in row r
                    NZ[r] = int(-A[r, m])
                    LZ[r] = j
                    
                    # Mark A[r,m] as an assigned zero in the matrix
                    A[r, m] = 0
                    
                    # And in the assignment vector
                    C[m] = r
                    
                    # Remove A[i,j] from unassigned list
                    A[i, lj] = A[i, j]
                    
                    # Update last/next pointers in row r
                    NZ[i] = int(-A[i, j])
                    LZ[i] = lj
                    
                    # Mark A[r,m] as an assigned zero in the matrix
                    A[i, j] = 0
                    
                    # And in the assignment vector
                    C[j] = i
                    
                    # Stop search
                    break
    
    # Create vector with list of unassigned rows
    # Mark all rows have assignment
    r = np.zeros(n, dtype=int)
    rows = C[C != 0].astype(int)
    r[rows] = rows
    empty = np.where(r == 0)[0]
    
    # Create vector with linked list of unassigned rows
    U = np.zeros(n + 1, dtype=int)
    U[n] = empty[0] if len(empty) > 0 else 0
    for i in range(len(empty) - 1):
        U[empty[i]] = empty[i + 1]
    if len(empty) > 0:
        U[empty[-1]] = 0
    
    return A, C, U


def hmflip(A, C, LC, LR, U, l, r):
    """Flip assignment state of all zeros along a path"""
    n = A.shape[0]
    
    while True:
        # Move assignment in column l to row r
        C[l] = r
        
        # Find zero to be removed from zero list
        # Find zero before this
        m = np.where(A[r, :] == -l)[0]
        if len(m) > 0:
            m = m[0]
            # Link past this zero
            A[r, m] = A[r, l]
        
        A[r, l] = 0
        
        # If this was the first zero of the path
        if LR[r] < 0:
            # Remove row from unassigned row list and return
            U[n] = U[r]
            U[r] = 0
            return A, C, U
        else:
            # Move back in this row along the path and get column of next zero
            l = int(LR[r])
            
            # Insert zero at (r,l) first in zero list
            A[r, l] = A[r, A.shape[1] - 1]
            A[r, A.shape[1] - 1] = -l
            
            # Continue back along the column to get row of next zero in path
            r = int(LC[l])


def hmreduce(A, CH, RH, LC, LR, SLC, SLR):
    """Reduce parts of cost matrix in the Hungarian method"""
    n = A.shape[0]
    
    # Find which rows are covered, i.e. unlabelled
    coveredRows = LR == 0
    
    # Find which columns are covered, i.e. labelled
    coveredCols = LC != 0
    
    r = np.where(~coveredRows)[0]
    c = np.where(~coveredCols)[0]
    
    # Get minimum of uncovered elements
    if len(r) > 0 and len(c) > 0:
        m = np.min(A[np.ix_(r, c)])
        
        # Subtract minimum from all uncovered elements
        A[np.ix_(r, c)] = A[np.ix_(r, c)] - m
        
        # Check all uncovered columns
        for j in c:
            # And uncovered rows in path order
            for i in SLR:
                # If this is a (new) zero
                if A[i, j] == 0:
                    # If the row is not in unexplored list
                    if RH[i] == 0:
                        # Insert it first in unexplored list
                        RH[i] = RH[n]
                        RH[n] = i
                        # Mark this zero as "next free" in this row
                        CH[i] = j
                    
                    # Find last unassigned zero on row I
                    row = A[i, :]
                    colsInList = -row[row < 0]
                    if len(colsInList) == 0:
                        # No zeros in the list
                        l = A.shape[1] - 1
                    else:
                        l = colsInList[row[colsInList] == 0]
                        if len(l) > 0:
                            l = int(l[0])
                        else:
                            l = A.shape[1] - 1
                    
                    # Append this zero to end of list
                    A[i, l] = -j
        
        # Add minimum to all doubly covered elements
        r = np.where(coveredRows)[0]
        c = np.where(coveredCols)[0]
        
        # Take care of the zeros we will remove
        if len(r) > 0 and len(c) > 0:
            i, j = np.where(A[np.ix_(r, c)] <= 0)
            i = r[i]
            j = c[j]
            
            for k in range(len(i)):
                # Find zero before this in this row
                lj = np.where(A[i[k], :] == -j[k])[0]
                if len(lj) > 0:
                    lj = int(lj[0])
                    # Link past it
                    A[i[k], lj] = A[i[k], j[k]]
                    # Mark it as assigned
                    A[i[k], j[k]] = 0
            
            A[np.ix_(r, c)] = A[np.ix_(r, c)] + m
    
    return A, CH, RH
