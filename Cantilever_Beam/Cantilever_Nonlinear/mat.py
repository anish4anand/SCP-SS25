import numpy as np


def aux_f(F):
    # Compute invariants and derivatives for 2D/3D F
    C = F.T @ F
    J = np.linalg.det(F)
    Ic = np.trace(C)
    C_inv = np.linalg.inv(C)

    return {
        "J": J,
        "Ic": Ic,
        "C": C,
        "C_inv": C_inv,
    }


def tensor2voigt(T, stress=True):
    # Convert 2x2 symmetric tensor to Voigt notation (2D)
    # stress=True: [T11, T22, T12], strain: [T11, T22, 2*T12]
    if not np.allclose(T, T.T):
        raise ValueError("Input tensor is not symmetric.")
    T11, T22, T12 = T[0, 0], T[1, 1], T[0, 1]
    if stress:
        return np.array([T11, T22, T12])
    else:
        return np.array([T11, T22, 2 * T12])


def dyadic_product(A, B):
    # Dyadic product for 2D tensors
    Av = tensor2voigt(A)
    Bv = tensor2voigt(B)
    return np.outer(Av, Bv)


def dCinv_dC(C_inv):

    C11 = C_inv[0, 0]
    C12 = C_inv[0, 1]
    C22 = C_inv[1, 1]

    dc11 = C11**2
    dc12 = C12**2
    dc13 = 2 * C11 * C12
    dc21 = C12**2
    dc22 = C22**2
    dc23 = 2 * C22 * C12
    dc31 = C11 * C12
    dc32 = C22 * C12
    dc33 = C11 * C22 + C12**2

    dCinv = -np.array(
        [
            [dc11, dc12, dc13],
            [dc21, dc22, dc23],
            [dc31, dc32, dc33],
        ]
    )
    return dCinv


def mat_model(F_qp, MAT, theta_qp, theta_0, DthetaDx):
    """
    Evaluate PK2 and tangent for all quadrature points
    F_qp : (n_qp, 2, 2)
    theta_qp : (n_qp,)
    Returns:
        PK2_voigt : (n_qp, 3)
        D : (n_qp, 3, 3)
    """
    n_qp = F_qp.shape[0]
    PK2_voigt = np.zeros((n_qp, 3))
    D = np.zeros((n_qp, 3, 3))
    Q = np.zeros((n_qp, 2))
    lam, mu, beta, kappa = MAT["lhs"], MAT["mhs"], MAT["beta"], MAT["kappa"]

    for i in range(n_qp):
        F = F_qp[i]
        theta = theta_qp[i]
        res = aux_f(F)
        C, C_inv, J = res["C"], res["C_inv"], res["J"]

        # Stress
        PK2 = (
            mu * (np.eye(2) - C_inv)
            + lam * np.log(J) * C_inv
            - beta * (theta - theta_0) * C_inv
        )
        PK2_voigt[i] = tensor2voigt(PK2)

        # Tangent
        D[i] = (lam * np.log(J) - mu - beta * (theta - theta_0)) * dCinv_dC(
            C_inv
        ) + 0.5 * lam * dyadic_product(C_inv, C_inv)

        # Heat flux

        Q[i] = -kappa * J * (C_inv @ DthetaDx[i, 0, :].T)

        # Precompute dyadic product of C inv with itself
        dy_Cinv = dyadic_product(C_inv, C_inv)

        # Precompute dCinv_dC
        dCinv = dCinv_dC(C_inv)

    return PK2_voigt, D, dy_Cinv, dCinv, Q
