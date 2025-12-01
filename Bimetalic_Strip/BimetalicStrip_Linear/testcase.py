# --- Imports ---
from mpi4py import MPI
import numpy as np

import dolfinx.fem as dfem
import dolfinx.mesh as dmesh
import ufl

from frontend_dolfinx.KernelData import KernelData
from frontend_dolfinx.NeumannBC import NeumannBC
from solver import solve_system


# --- Case setup ---
# --- Material parameter
matpar_domain0 = {
    "lhS": 7.81e10,
    "mhS": 4.39e10,
    "alpha_t": 8.5 * 1e-6,
    "rho": 5200,
    "c_t": 520,
    "k_t": 22,
}
matpar_domain1 = {
    "lhS": 8.03e10,
    "mhS": 4.14e10,
    "alpha_t": 18 * 1e-6,
    "rho": 8530,
    "c_t": 380,
    "k_t": 120,
}

# Reference temperature
theta_0 = 300.0

# --- Mesh generation
l_domain = [0.1, 0.0015]  # length of beam along x and y.
n_elmt = [120, 8]  # Discretization along x and y.

# Create rectangle mesh
msh = dmesh.create_rectangle(
    MPI.COMM_WORLD,
    [np.array([0, 0]), np.array([l_domain[0], l_domain[1]])],
    [n_elmt[0], n_elmt[1]],
    cell_type=dmesh.CellType.triangle,
    diagonal=dmesh.DiagonalType.left,
)

# Mark boundary elements wit tag
boundaries = [
    (1, lambda x: np.isclose(x[0], 0)),
    (2, lambda x: np.isclose(x[1], 0)),
    (3, lambda x: np.isclose(x[0], l_domain[0])),
    (4, lambda x: np.isclose(x[1], l_domain[1])),
]

facet_indices, facet_markers = [], []
for marker, locator in boundaries:
    facets = dmesh.locate_entities(msh, 1, locator)
    facet_indices.append(facets)
    facet_markers.append(np.full(len(facets), marker))

facet_indices = np.array(np.hstack(facet_indices), dtype=np.int32)
facet_markers = np.array(np.hstack(facet_markers), dtype=np.int32)
sorted_facets = np.argsort(facet_indices)
facet_function = dmesh.meshtags(
    msh, 1, facet_indices[sorted_facets], facet_markers[sorted_facets]
)
ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_function)

# --- Set spatially varying material parameters
# Assumption: domain_1 y <= 0.05, domain_2 y > 0.05


# Identifier functions for the two domains
def domain_0(x):
    return x[1] <= 0.9


def domain_1(x):
    return x[1] >= 0.9


# Cells within the two domains
cells_0 = dmesh.locate_entities(msh, msh.topology.dim, domain_0)
cells_1 = dmesh.locate_entities(msh, msh.topology.dim, domain_1)

# Add material parameters in DG0 space
matvec = []

V_dg0 = dfem.FunctionSpace(msh, ("DG", 0))

for key in matpar_domain0:
    matvec.append(dfem.Function(V_dg0))
    matvec[-1].x.array[cells_0] = matpar_domain0[key]
    matvec[-1].x.array[cells_1] = matpar_domain1[key]

# --- Setup function spaces
elmt_order = 1

# Define finite element
elmt_u = ufl.VectorElement("Lagrange", msh.ufl_cell(), elmt_order)
elmt_t = ufl.FiniteElement("Lagrange", msh.ufl_cell(), elmt_order)

# Define function space
V_ut = dfem.FunctionSpace(msh, ufl.MixedElement(elmt_u, elmt_t))
V_u, v_to_vu = V_ut.sub(0).collapse()
V_t, v_to_vt = V_ut.sub(1).collapse()

# --- Set dirichlet-boundary conditions
bc_esnt_dofs = []
bc_esnt_values = []

# displacement
# left (no horizontal displacement)
facets = facet_function.indices[facet_function.values == 1]
dofs = dfem.locate_dofs_topological((V_ut.sub(0).sub(0), V_u.sub(0)), 1, facets)[0]

bc_esnt_dofs.append(dofs)
bc_esnt_values.append(0 * np.ones(dofs.shape[0]))

# left (no vertical displacement)
facets = facet_function.indices[facet_function.values == 1]
dofs = dfem.locate_dofs_topological((V_ut.sub(0).sub(1), V_u.sub(1)), 1, facets)[0]

bc_esnt_dofs.append(dofs)
bc_esnt_values.append(0 * np.ones(dofs.shape[0]))

# temperature
# top (t = 0)
facets = facet_function.indices[facet_function.values == 2]
dofs = dfem.locate_dofs_topological((V_ut.sub(1), V_t), 1, facets)[0]

bc_esnt_dofs.append(dofs)
bc_esnt_values.append(theta_0 * np.ones(dofs.shape[0]))

# --- Set Neumann-boundary conditions
neumann_bc = NeumannBC(V_ut, facet_function)
P = 120e3 / l_domain[1] ** 2
Q = 100e3 / l_domain[1] ** 2

neumann_bc.set_traction([0, 0], [3])
neumann_bc.set_heatflux(-3.5e5, [4])
neumann_bc.set_heatflux(-3.5e5, [3])
neumann_bc.set_heatflux(3.5e5, [2])

# --- Set volumetric sources
b = dfem.Function(V_u)
r = dfem.Function(V_t)

# --- Initialise KernelData ---
kernel_data = KernelData(V_ut)
kernel_data.set_quadrature_rule(1)
kernel_data.tabulate_shpfkt()
kernel_data.init_isomap()
kernel_data.set_volumeforces(b)
kernel_data.set_heatsource(r)

# --- Perform calculation ---
# Set initial values
kernel_data.Un.x.array[v_to_vt] = theta_0

# Solve system
solve_system(
    kernel_data, 0.1, 10, matvec, theta_0, bc_esnt_dofs, bc_esnt_values, neumann_bc
)
