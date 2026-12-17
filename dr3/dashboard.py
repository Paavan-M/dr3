"""One self-contained HTML page: report, dense model, confidence model, coverage map."""
import numpy as np
import plotly.graph_objects as go

from .reconstruct import read_ply

CARD = "background:white; border-radius:10px; padding:20px; margin-bottom:20px;"


def _dense_figure(fused_ply, box, max_points=150_000):
    v = read_ply(fused_ply)
    xyz = np.column_stack([v["x"], v["y"], v["z"]])
    rgb = np.column_stack([v["red"], v["green"], v["blue"]])
    inside = np.all((xyz >= box[0]) & (xyz <= box[1]), axis=1)
    xyz, rgb = xyz[inside], rgb[inside]
    keep = np.random.default_rng(0).choice(len(xyz), size=min(len(xyz), max_points), replace=False)
    fig = go.Figure(go.Scatter3d(x=xyz[keep, 0], y=xyz[keep, 1], z=xyz[keep, 2], mode="markers",
                                 marker=dict(size=1.2, color=[f"rgb({r},{g},{b})" for r, g, b in rgb[keep]])))
    fig.update_layout(scene=dict(aspectmode="data"), height=700, title="Dense 3D model (reliable area)")
    return fig


def build_dashboard(path, report, q, cams, conf_map, targets, fused_ply=None, box=None):
    figs = []
    if fused_ply is not None and fused_ply.exists():
        figs.append(_dense_figure(fused_ply, box))

    show = q.sample(min(len(q), 40000), random_state=0)
    f3 = go.Figure()
    f3.add_trace(go.Scatter3d(x=show["x"], y=show["y"], z=show["z"], mode="markers", name="3D points",
                              marker=dict(size=1.5, color=show["confidence"], colorscale="RdYlGn",
                                          cmin=0, cmax=1, colorbar=dict(title="confidence"))))
    f3.add_trace(go.Scatter3d(x=cams[:, 0], y=cams[:, 1], z=cams[:, 2], mode="markers",
                              marker=dict(size=3, color="blue"), name="drone cameras"))
    f3.update_layout(scene=dict(aspectmode="data"), height=650, title="Model coloured by confidence")
    figs.append(f3)

    fm = go.Figure(go.Heatmap(z=conf_map, colorscale="RdYlGn", zmin=0, zmax=1, colorbar=dict(title="confidence")))
    fm.add_trace(go.Scatter(x=targets["cu"], y=targets["cv"], mode="markers+text", name="recapture targets",
                            text=[str(p) for p in targets["priority"]],
                            marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(color="blue", width=2))))
    fm.update_layout(height=550, title="Coverage map and recapture targets", yaxis=dict(scaleanchor="x"))
    figs.append(fm)

    rows = "".join(f"<tr><td>{k.replace('_', ' ')}</td><td><b>{v}</b></td></tr>" for k, v in report.items())
    charts = "".join(
        f"<div style='{CARD}'>{f.to_html(full_html=False, include_plotlyjs='cdn' if i == 0 else False)}</div>"
        for i, f in enumerate(figs))
    html = ("<html><body style='font-family:Arial; margin:30px; background:#eef1f5'>"
            "<h1>Drone 3D Reconstruction: Quality Report</h1>"
            f"<div style='{CARD}'><h2>Overall: {report['grade']}</h2><table>{rows}</table></div>"
            f"{charts}</body></html>")
    path.write_text(html, encoding="utf-8")
