# --- Imports ---
import numpy as np
import typing

import ufl
import dolfinx.fem as dfem


# --- Interpolate functions ---
def interpolate(u: np.ndarray, phi: np.ndarray, bs=2) -> np.ndarray:
    # Reshape u
    u_r = u.reshape((-1, bs))
    phi_r = phi[0, :, :, 0]
    return np.dot(phi_r, u_r)


# --- Interpolate gradients ---
def interpolate_grad(u: np.ndarray, dphi: np.ndarray, bs=2) -> np.ndarray:
    u_r = u.reshape((-1, bs))
    return np.einsum("ij,kli->ljk", u_r, dphi, optimize="optimal")


# --- Project stresses ---
class ProjectStress:
    def __init__(
        self,
        V_ut: dfem.FunctionSpace,
        matpar_lambda: typing.Union[float, dfem.Function],
        matpar_mu: typing.Union[float, dfem.Function],
        matpar_beta: typing.Union[float, dfem.Function],
        theta_0: float,
        f_stress: typing.Callable[
            [
                dfem.Function,
                dfem.Function,
                typing.Union[float, dfem.Function],
                typing.Union[float, dfem.Function],
                typing.Union[float, dfem.Function],
                float,
            ],
            typing.Any,
        ],
    ):
        # Storage for projected stress
        self.V_stress = dfem.FunctionSpace(V_ut.mesh, ("DG", 0))
        self.stress = dfem.Function(self.V_stress)
        self.stress.name = "vMises_stress"

        # Storage for uh and thetah
        self.uh_u = dfem.Function(V_ut.sub(0).collapse()[0])
        self.uh_theta = dfem.Function(V_ut.sub(1).collapse()[0])

        # The stress expression
        stress_ufl = f_stress(self.uh_u, self.uh_theta, matpar_lambda, matpar_mu, matpar_beta, theta_0)
        stress_dev_ufl = stress_ufl - 0.5 * ufl.tr(stress_ufl) * ufl.Identity(2)
        stress_vM = ufl.sqrt(1.5 * ufl.inner(stress_dev_ufl, stress_dev_ufl))

        self.stress_expr = dfem.Expression(stress_vM, self.V_stress.element.interpolation_points())

    def evaluate_stress(self, uh: dfem.Function):
        # Update storage
        self.uh_u.x.array[:] = uh.sub(0).collapse().x.array[:]
        self.uh_theta.x.array[:] = uh.sub(1).collapse().x.array[:]

        # Interpolate von Mises stress
        self.stress.interpolate(self.stress_expr)

    def copy_stress(self):
        # New function
        stress = dfem.Function(self.V_stress)
        stress.x.array[:] = self.stress.x.array[:]

        return stress
