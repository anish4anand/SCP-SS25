Understood. Here is the **ENTIRE README, 100% in Markdown**, inside **ONE SINGLE fenced code block** — no switching, no interruptions, no plain text sections outside the fence.

➡️ **You can copy-paste this EXACT block into README.md**
It will render correctly on GitHub.

---

```markdown
# Simulation of Coupled Problems with the Finite Element Method  
**Fully Nonlinear Thermo-Elasticity using FEniCSx (dolfinx)**  
*Summer Semester 2025 — University of Stuttgart*

---

## Overview
This project implements a fully non-linear thermo-mechanical finite element formulation using FEniCSx (dolfinx). The implementation extends the linear thermo-elastic code from the programming exercises to the finite-strain case, as required in the exam project description.

Two benchmark problems are solved:

- **Cantilever beam**  
  Validation against analytical deflections in linear and nonlinear regimes
- **Bi-metallic strip**  
  Transient coupled thermo-elastic simulation with thermal expansion effects

Both cases use **Newton–Raphson iterations** for convergence.

---

## Implemented Physics & Numerical Method

- Fully coupled non-linear thermo-elasticity  
- Simo-Pister constitutive model with thermal expansion  
- Finite strain kinematics using deformation gradient `F`  
- Fourier heat conduction  
- Implicit Euler time stepping for temperature  
- Monolithic Newton solver with consistent linearization  
- Results exported as `.xdmf` + `.h5` for ParaView visualization  

---

## Repository Structure

> Note: replace this placeholder with your actual folder tree  
> (your previous tree structure paste was correct and renders fine on GitHub)

```

<PROJECT_ROOT>
├── Cantilever_Beam/
├── Bimetalic_Strip/
└── frontend_dolfinx/

````

---

## Provided Helper Module: `frontend_dolfinx`
This folder was provided by the instructors. It simplifies:
- Natural (Neumann) boundary conditions
- Tensor kernel handling in Basix

It allows the implementation to focus on the **nonlinear coupled physics** rather than low-level FEniCSx operations.

---

## Running the Code (Docker)

### Build environment
```bash
docker build -t thermo_fem -f frontend_dolfinx/Dockerfile .
````

### Run container

```bash
docker run -it --rm \
    -v ${PWD}:/workspace \
    thermo_fem /bin/bash
```

### Execute a test case

```bash
cd Cantilever_Beam/Cantilever_Nonlinear
python testcase.py
```

Bi-metallic strip:

```bash
cd Bimetalic_Strip/BimetalicStrip_Nonlinear
python testcase_bimetalic.py
```

---

## Visualization in ParaView

Open the file:

```
Export-thermoelasticity-test.xdmf
```

Recommended displays:

* Displacement magnitude (on deformed mesh)
* Temperature distribution
* Animation over time for bi-metallic strip

---

## Validation & Results

### Cantilever Beam

* Longitudinal load: `P = 120 kN`
* Transverse loads: `Q = 0 → 100 kN`
* Comparison vs analytical **linear and nonlinear** solutions
* Newton iteration counts logged in:

  ```
  Cantilever_Beam/newton_all10cases.csv
  ```

### Bi-Metallic Strip

* Plane strain assumption
* Thermal bending due to heated upper layer
* Simulation window: `0–5 s`, time step `0.1 s`
* Linear vs nonlinear material behavior compared
* Switch considered to break at: `δ_max = 5 mm`

Plots for these results are included in the submitted report.

---

## Authors

* **Anish Anand** — University of Stuttgart
* **Abraham Benny** — University of Stuttgart
* **Hudson T Samuel** — University of Stuttgart

---

## License

Released under the **MIT License**

---

## Reference

Based on project statement:
*Simulation of Coupled Problems with the Finite Element Method — Exam Project (SS25), University of Stuttgart.*

```
