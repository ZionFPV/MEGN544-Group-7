# Robo544 simulation

## View the results without Aeralith

Download the [8-second simulation video](output/Robo544-Aeralith.mp4) and open it in a video player, or view [all three plots in one PDF](output/Robo544-Figures.pdf). No Python setup is needed to view the results.

- Individual plots show [joint angles](output/JointAngles.png), [joint torques](output/JointTorques.png) and [tracking error](output/TrackingError.png).
- The [dynamics data](output/Dynamics.csv) and [joint trajectory](output/JointTrajectory.csv) open in a spreadsheet.

## Run the simulation in Python

Run the following from the repository root with Python 3.13. NumPy is the only dependency for simulated 3D measurements.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -B src/main.py
.venv\Scripts\python -B src/PlotResults.py
```

These commands regenerate the CSV files and figures in `output/`. The video is a separate recording of the included run.

## Optional Aeralith playback

For the local Studio project, stop playback and select **Robo544: simulate and export to Aeralith** in VS Code with the .venv interpreter selected. The equivalent command is

```powershell
.venv\Scripts\python -B src/main.py --project "../Aeralith Projects/Robo544"
```

Open Robo544 in Studio, select **Play** and **Simulation**. Run Python again after changing CameraTargets.csv. Each row gives time in seconds and a simulated camera-frame XYZ point in meters. Start at zero, use increasing times and end on a multiple of 0.1 s. Repeat the first and last points for a stationary lead-in and finish. The supplied example holds for approximately one second at each end.

## Model and conventions

- The base-aligned simulated camera uses identity rotation and translation (0, 0.050, 0.010) m. The model adds that translation to each 3D observation. These are synthetic coordinates. Pixel detection and physical calibration are outside the experiment.
- Standard DH parameters are a = (0, 0, 0), d = (0.2, 0.2, 0.2) m and alpha = (−π/2, π/2, 0). The beam points along local +Y, with vertical component sin(q2) sin(q3). Its visible tip lies 0.2325 m from the wrist center including the 32.5 mm housing. Home is approximately (−0.13°, 19.87°, 40.10°) in DH coordinates.
- **src/Arm.py** stores the 200 mm Onshape model's masses, centers of mass and inertia tensors directly in the DH frames. The model assumes solid ABS. Link 2 includes the upright, with the two inertias combined using the parallel-axis theorem. Update these constants manually if the geometry or material changes.
- The target follows constant-acceleration blends of the camera observations. At 10 Hz, inverse kinematics chooses the positive-wrist, negative-local-X branch. Joint waypoints are blended at 60 Hz. The independent target path and the joint path can differ between waypoints.

## Dynamics and outputs

Newton–Euler evaluates τ = M(q) q̈ + C(q, q̇) q̇ + g(q) at every sample with gravity along base −Z and zero tool load. Computed-torque PD uses q̈_cmd = q̈_ref + 144(q_ref − q) + 24(q̇_ref − q̇) with feedback limited to ±100 rad/s². The forward solve uses the mass matrix from unit accelerations and holds acceleration constant for each 1/60 s step. Reference and simulated joints agree to numerical precision for this matched model starting at rest. This run assumes ideal actuators and omits friction and contact.

- **output/Dynamics.csv** contains DH reference angles, velocities, accelerations, inverse-dynamics torques, simulated angles, commanded torques and Euclidean beam-tip error in meters.
- **output/JointTrajectory.csv** contains time, simulated angles and base-frame targets. All three URDF axes reverse the positive DH directions, so playback angles equal −q. Studio maps positions from (x, y, z) to (x, z, −y).
- **--project** checks for the Robo544 playback script and writes Scripts/JointTrajectory.csv. Studio visualizes Python's simulated motion. Torque data stays in Dynamics.csv.
