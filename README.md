Simulation of Coupled Problems with the Finite Element Method

Summer Semester 2025 — University of Stuttgart

Overview

This project implements a fully non-linear thermo-mechanical finite element formulation using FEniCSx (dolfinx). The implementation extends the linear thermo-elastic code from the programming exercises to the finite-strain case, as required in the exam project description.

Two benchmark problems are solved:

• Cantilever beam — validation against analytical deflections in linear and nonlinear regimes
• Bi-metallic strip — transient coupled thermo-elastic simulation with thermal expansion effects

Both problems use Newton–Raphson iterations for convergence.

Implemented Physics & Numerical Method

• Fully coupled nonlinear thermo-elasticity
• Simo–Pister constitutive model with thermal expansion
• Finite strain kinematics
• Fourier heat conduction
• Implicit Euler time stepping for temperature
• Monolithic Newton solver
• Output fields written as .xdmf + .h5 for ParaView

Repository Structure

(Indented text below — preserves correctly inside README)

.
├── README.md
├── Cantilever_Beam/
│   ├── newton_all10cases.csv
│   ├── Cantilever_Linear/
│   ├── Cantilever_Nonlinear/
│   └── Nonlinear_pure_mechanical/
│       (each contains: frontend_dolfinx/*, assembly.py, solver.py, testcase.py, utils.py, mat.py*)
│       *frontend_dolfinx simplifies handling natural boundary conditions and element kernel data using Basix
│       *mat.py only in nonlinear formulations
│
├── Bimetalic_Strip/
│   ├── BimetalicStrip_Linear/
│   └── BimetalicStrip_Nonlinear/



Each test folder is self-contained and runnable independently.

Software Requirements
Component	Version / Notes
Python	3.12
dolfinx	Provided by Docker environment
NumPy, SciPy, UFL, typing	Installed inside container
ParaView	≥ 5.10 (for XDMF visualization)
Running the Code using Docker

A preconfigured environment is provided through frontend_dolfinx.

Build

docker build -t thermo_fem -f frontend_dolfinx/Dockerfile .


Run

docker run -it --rm ^
    -v %cd%:/workspace ^
    thermo_fem /bin/bash


Inside the container:

cd Cantilever_Beam/Cantilever_Nonlinear
python testcase.py


For the bi-metallic strip:

cd Bimetalic_Strip/BimetalicStrip_Nonlinear
python testcase_bimetalic.py

Visualization in ParaView

1. Open:
Export-thermoelasticity-test.xdmf
2. Enable “Apply”
3. Show:
• Displacement magnitude
• Temperature field
• Animation over time for bi-metallic strip

Validation & Results
Cantilever Beam

• L = 1.5 m, a = 0.1 m
• Normal load: P = 120 kN
• Transverse load: Q ∈ [0, 100 kN], 10 linear steps
• Maximum deflections compared vs. analytical
• Newton iteration counts stored in:
Cantilever_Beam/newton_all10cases.csv

Bi-Metallic Strip

• Plane strain, two-material laminate
• Thermal bending due to top-layer heating
• Simulation time: 5 s, Δt = 0.1 s
• Plots: displacement/time, temperature/time
• Linear vs nonlinear behavior evaluated
• Contact switch functional requirement:
Break when δ_max = 5 mm

(Final figures included in the submitted report)

Authors

• Anish Anand — University of Stuttgart
• Abraham Benny — University of Stuttgart
• Hudson T Samuel — University of Stuttgart

License

MIT License applies to all source code in this repository.

Reference

Problem formulation based on:

Simulation of Coupled Problems with the Finite Element Method — Exam Project (SS25), University of Stuttgart.
