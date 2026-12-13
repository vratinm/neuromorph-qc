"""Renders static/brand/hero_fsaverage.png, the page-header image: the public fsaverage5 template brain (shipped with
nilearn), shaded by sulcal depth in neutral grey. No patient data. Run from the project root."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from nilearn import datasets, surface
# Public template brain shipped with nilearn (fsaverage5): no patient data. Shaded by sulcal depth.
fs = datasets.load_fsaverage("fsaverage5"); sd = datasets.load_fsaverage_data(mesh="fsaverage5", data_type="sulcal")
cm = LinearSegmentedColormap.from_list("grey", ["#0d0d0e", "#2c2c2e", "#5d5d60", "#a3a3a6", "#e4e4e6"])
coords, faces = surface.load_surf_mesh(fs["pial"].parts["left"])
sulc = np.asarray(sd.data.parts["left"]).ravel()
g = (-sulc - np.percentile(-sulc, 2)) / np.ptp(np.percentile(-sulc, [2, 98])); g = np.clip(g, 0, 1)
# light from the upper left: Lambert term per face mixed with the gyral value
v = coords[faces]; fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
vn = np.zeros_like(coords)
for k in range(3): np.add.at(vn, faces[:, k], fn)
vn /= np.linalg.norm(vn, axis=1, keepdims=True)          # smooth vertex normals, so the mesh reads as tissue, not facets
L = np.array([-0.9, 0.2, 0.5]); L /= np.linalg.norm(L)
lamv = np.clip(vn @ L, 0, 1)
val = (0.6 * g + 0.4 * lamv)[faces].mean(1)
fig = plt.figure(figsize=(16, 4.5), dpi=150, facecolor="#0b0b0c")
ax = fig.add_axes([-0.05, -0.9, 1.1, 2.9], projection="3d"); ax.set_facecolor("#0b0b0c")
tri = ax.plot_trisurf(coords[:, 0], coords[:, 1], coords[:, 2], triangles=faces, linewidth=0, antialiased=False, shade=False)
tri.set_facecolor(cm(val)); tri.set_edgecolor("none")
ax.view_init(elev=12, azim=180); ax.set_box_aspect(np.ptp(coords, 0)); ax.set_axis_off()
fig.savefig("static/brand/hero_fsaverage.png", facecolor=fig.get_facecolor())
print("ok")
