# Name: Yusuf Çavuş
# Student ID: 150230013

import numpy as np

def power_iteration(M, num_simulations=1000, epsilon=1e-10):
    """
    Finds the largest eigenvalue and its corresponding eigenvector of a symmetric matrix M
    using Power Iteration.
    """
    n = M.shape[0]
    # Initialize with a random vector
    b_k = np.random.rand(n)
    
    # check if matrix is zero
    if np.allclose(M, 0):
        b_k = np.zeros(n)
        b_k[0] = 1.0
        return 0.0, b_k

    for _ in range(num_simulations):
        b_k1 = np.dot(M, b_k)
        
        norm = np.linalg.norm(b_k1)
        
        if norm == 0:
            break
            
        b_k_next = b_k1 / norm
        
        # Check convergence
        if np.allclose(b_k, b_k_next, atol=epsilon) or np.allclose(b_k, -b_k_next, atol=epsilon):
            b_k = b_k_next
            break
            
        b_k = b_k_next

    eigenvalue = np.dot(b_k.T, np.dot(M, b_k)) / np.dot(b_k.T, b_k)
    return eigenvalue, b_k

# QR Decomposition using Gram-Schmidt
def qr_decomposition(A):
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))
    
    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            R[i, j] = np.dot(Q[:, i], A[:, j])
            v = v - R[i, j] * Q[:, i]
        
        R[j, j] = np.linalg.norm(v)
        if R[j, j] > 1e-10:
            Q[:, j] = v / R[j, j]
    
    return Q, R

# Eigenvalue decomposition using QR iteration
def eigen_qr(M, max_iter=1000, tol=1e-10):
    n = M.shape[0]
    Ak = M.copy().astype(float)
    Q_total = np.eye(n)
    
    for _ in range(max_iter):
        Q, R = qr_decomposition(Ak)
        Ak = np.dot(R, Q)
        Q_total = np.dot(Q_total, Q)
        
        # check convergence: off-diagonal elements should be near zero
        off_diag = np.sqrt(np.sum(Ak**2) - np.sum(np.diag(Ak)**2))
        if off_diag < tol:
            break
    
    eigenvalues = np.diag(Ak)
    eigenvectors = Q_total
    return eigenvalues, eigenvectors

def custom_svd(A, method='qr'):
    """
    Computes SVD of A.
    method='qr' uses QR iteration (more stable).
    method='power' uses Power Iteration with deflation.
    """
    m, n = A.shape
    
    M = np.dot(A.T, A)
    
    if method == 'qr':
        eigenvalues, V = eigen_qr(M)
        # sort descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        V = V[:, idx]
        # clamp negative eigenvalues
        eigenvalues = np.maximum(eigenvalues, 0)
    else:
        eigenvalues_list = []
        eigenvectors_list = []
        
        M_deflated = M.copy()
        for i in range(n):
            eigenvalue, eigenvector = power_iteration(M_deflated)
            
            if eigenvalue < 0:
                eigenvalue = 0.0
                
            eigenvalues_list.append(eigenvalue)
            eigenvectors_list.append(eigenvector)
            
            # deflate
            M_deflated = M_deflated - eigenvalue * np.outer(eigenvector, eigenvector)
        
        eigenvalues = np.array(eigenvalues_list)
        V = np.column_stack(eigenvectors_list)
        
        # sort descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        V = V[:, idx]
    
    S = np.sqrt(eigenvalues)
    
    k = min(m, n)
    U = np.zeros((m, k))
    
    rank = 0
    for i in range(k):
        if S[i] > 1e-10:
            U[:, i] = np.dot(A, V[:, i]) / S[i]
            rank += 1
        else:
            break
            
    if rank < k:
        for i in range(m):
            if rank == k:
                break
            
            e = np.zeros(m)
            e[i] = 1.0
            
            for j in range(rank):
                e = e - np.dot(U[:, j], e) * U[:, j]
                
            norm = np.linalg.norm(e)
            if norm > 1e-10:
                U[:, rank] = e / norm
                rank += 1

    k = min(m, n)
    S = S[:k]
    
    return U, S, V.T

if __name__ == "__main__":
    np.random.seed(42)
    
    print("--- SVD Implementation Comparison ---")
    
    # Generate a random 4x3 matrix
    A = np.random.rand(4, 3)
    
    print("\nOriginal Matrix A:")
    print(A)
    
    # Numpy SVD (reference)
    U_np, S_np, Vt_np = np.linalg.svd(A, full_matrices=False)
    
    for method in ['qr', 'power']:
        print(f"\n--- Method: {method.upper()} ---")
        
        U_custom, S_custom, Vt_custom = custom_svd(A, method=method)
        
        print(f"Singular Values: {S_custom}")
        
        # Reconstruction
        Sigma_custom = np.diag(S_custom)
        A_reconstructed = np.dot(U_custom, np.dot(Sigma_custom, Vt_custom))
        reconstruction_error = np.linalg.norm(A - A_reconstructed)
        print(f"Reconstruction Error: {reconstruction_error:.2e}")
        
        # Orthogonality Check
        n = A.shape[1]
        U_orth_error = np.linalg.norm(np.dot(U_custom.T, U_custom) - np.eye(n))
        V_orth_error = np.linalg.norm(np.dot(Vt_custom, Vt_custom.T) - np.eye(n))
        print(f"U Orthogonality Error: {U_orth_error:.2e}")
        print(f"V^T Orthogonality Error: {V_orth_error:.2e}")
    
    print(f"\nNumpy Reference Singular Values: {S_np}")
