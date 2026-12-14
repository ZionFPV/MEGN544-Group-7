from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


output = Path(__file__).resolve().parents[1] / "output"
colors = ["#1465ab", "#c24c19", "#00796d"]


def savePlot(fig, name, pdf):
    for axis in fig.axes:
        axis.grid(axis="y", color="#dde4eb", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.margins(x=0)
    fig.axes[-1].set_xlabel("Time (s)")
    fig.savefig(output / (name + ".png"), dpi=300)
    pdf.savefig(fig)
    plt.close(fig)


def plotResults():
    data = np.genfromtxt(output / "Dynamics.csv", names=True, delimiter=",")
    time = data["time_s"]
    plt.rcParams.update({"font.size": 11, "axes.titleweight": "bold",
                         "axes.titlepad": 14, "axes.labelpad": 8, "pdf.fonttype": 42})
    with PdfPages(output / "Robo544-Figures.pdf") as pdf:
        fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
        axis.set_title("Simulated joint angles", loc="left")
        axis.set_ylabel("Joint angle (degrees)")
        for joint, color in enumerate(colors, 1):
            angle = np.rad2deg(data[f"actual_q{joint}_rad"])
            axis.plot(time, angle, label=f"Joint {joint}", color=color, linewidth=2)
        axis.legend(ncols=3, frameon=False, loc="upper center")
        axis.margins(y=0.19)
        savePlot(fig, "JointAngles", pdf)

        fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, layout="constrained")
        axes[0].set_title("Joint torques from inverse dynamics", loc="left")
        for joint, (axis, color) in enumerate(zip(axes, colors), 1):
            torque = data[f"tau{joint}_Nm"] * 1000
            axis.plot(time, torque, color=color, linewidth=1.6)
            axis.set_ylabel(f"Joint {joint}\n(mN·m)")
            axis.margins(y=0.15)
        savePlot(fig, "JointTorques", pdf)

        fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
        error = data["tip_error_m"] * 1000
        peak = np.argmax(error)
        rms = np.sqrt(np.mean(error**2))
        axis.set_title("Distance from beam tip to target", loc="left")
        axis.set_ylabel("Tracking error (mm)")
        axis.plot(time, error, color=colors[0], linewidth=1.4)
        axis.fill_between(time, error, color=colors[0], alpha=0.09)
        axis.axhline(rms, linestyle="--", color=colors[1], label=f"RMS   {rms:.3f} mm")
        axis.legend(frameon=False, loc="upper right")
        axis.set_ylim(0, 1.22 * max(error.max(), 0.001))
        axis.scatter(time[peak], error[peak], color=colors[0], zorder=3)
        axis.annotate(f"Peak   {error[peak]:.3f} mm at {time[peak]:.2f} s",
                      (time[peak], error[peak]), xytext=(0, 12),
                      textcoords="offset points", ha="center")
        savePlot(fig, "TrackingError", pdf)


if __name__ == "__main__":
    plotResults()
