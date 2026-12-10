"""3D view of the CAD model: one merged mesh, so tens of thousands of solids stay
quick to draw. Isolating, hiding and highlighting work on the solid index of
each triangle."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pyvista as pv
from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QVBoxLayout, QWidget
from pyvistaqt import QtInteractor
from vtkmodules.vtkCommonDataModel import vtkPlane
from vtkmodules.vtkRenderingCore import vtkCellPicker, vtkProperty

from ..style import HIGHLIGHT_RGB
from ..tessellate import Mesh

# the most voxel faces drawn on the outside of a tally mesh; a finer mesh is drawn
# as its box
MAX_DRAWN_FACE_CELLS = 400_000
# the angle of each straight piece of a curve of a cylindrical mesh, and the most
# boundaries drawn in each direction of one
ARC_DEGREES = 5.0
MAX_BOUNDARY_LINES = 40


def _thin(edges: np.ndarray, most: int = MAX_BOUNDARY_LINES) -> np.ndarray:
    """Every nth edge (always the first and last) so that no more than about
    ``most`` are drawn."""
    step = max(1, -(-len(edges) // most))
    keep = np.unique(np.append(np.arange(0, len(edges), step), len(edges) - 1))
    return edges[keep]


class CadView(QWidget):
    """The 3D CAD view.

    Signals
    -------
    solid_picked(int)
        Solid index of a solid clicked in the view.
    """

    solid_picked = Signal(int)
    context_requested = Signal(int, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.plotter = QtInteractor(self)
        self.plotter.set_background("#ffffff", top="#dfe7f1")
        self.plotter.add_axes()
        self.plotter.enable_anti_aliasing("ssaa")
        layout.addWidget(self.plotter.interactor, 1)

        self._mesh: Mesh | None = None
        self._polydata: pv.PolyData | None = None
        self._colours: np.ndarray | None = None
        self._visible: np.ndarray | None = None  # bool per solid, None = all
        self._highlight: list[int] = []
        self._opacity = 1.0
        self._section: tuple | None = None
        self._overlay_actors: list[str] = []
        self._overlays: list[dict] = []
        # the clipping plane: (axis, offset, flip), None when off
        self._clip: tuple[int, float, bool] | None = None

        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.0005)
        self._press_position = None
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_press)
        self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        self._right_press_position = None
        self.plotter.iren.add_observer("RightButtonPressEvent", self._on_right_press)
        self.plotter.iren.add_observer(
            "RightButtonReleaseEvent", self._on_right_release
        )

    # ------------------------------------------------------------------ content

    def set_mesh(self, mesh: Mesh, colours: np.ndarray) -> None:
        """Show a mesh, coloured per solid."""
        self._mesh = mesh
        n = mesh.n_triangles
        points = mesh.vertices.reshape(-1, 3)
        faces = np.arange(3 * n, dtype=np.int64).reshape(n, 3)
        self._polydata = pv.PolyData.from_regular_faces(points, faces)
        self._polydata.cell_data["sid"] = mesh.solid_ids
        self._colours = colours
        self._visible = None
        self._highlight = []
        # the tallies belong to the model that was open
        self.set_tally_overlays([])
        self._redraw(reset_camera=True)

    def set_colours(self, colours: np.ndarray) -> None:
        self._colours = colours
        self._redraw()

    def set_visible(self, indices: list[int] | None) -> None:
        """Show only some solids (None shows all)."""
        if self._mesh is None:
            return
        if indices is None:
            self._visible = None
        else:
            n_solids = int(self._colours.shape[0])
            visible = np.zeros(n_solids, dtype=bool)
            visible[np.asarray(indices, dtype=int)] = True
            self._visible = visible
        self._redraw()

    def set_highlight(self, indices: list[int]) -> None:
        self._highlight = list(indices)
        self._draw_highlight()
        self._apply_clip()
        self.plotter.render()

    def set_opacity(self, opacity: float) -> None:
        self._opacity = opacity
        self._redraw()

    def set_section(self, axis: int | None, offset: float = 0.0, bbox=None) -> None:
        """Draw the slice plane of the CSG view (axis None hides it)."""
        self._section = None if axis is None else (axis, offset, bbox)
        self._draw_section()
        self.plotter.render()

    def bounds(self) -> tuple[float, ...] | None:
        """Bounding box of the model (xmin, xmax, ymin, ymax, zmin, zmax)."""
        return None if self._polydata is None else tuple(self._polydata.bounds)

    def set_clip(self, axis: int | None, offset: float = 0.0, flip: bool = False) -> None:
        """Cut the model and the tally meshes with a plane at ``offset`` along
        an axis (None switches the clipping off).

        The side with the larger coordinate is kept, or the smaller when
        ``flip``. The cut is made on the graphics card, so moving the plane is
        instant. The insides of the cut solids are drawn in grey, so that the
        cross section looks solid.
        """
        self._clip = None if axis is None else (int(axis), float(offset), bool(flip))
        self._apply_clip()
        self.plotter.render()

    def _apply_clip(self) -> None:
        """Put the clipping plane on every actor of the model and the tallies."""
        plane = None
        if self._clip is not None:
            axis, offset, flip = self._clip
            normal = [0.0, 0.0, 0.0]
            # the plane keeps the side its normal points to
            normal[axis] = -1.0 if flip else 1.0
            origin = [0.0, 0.0, 0.0]
            origin[axis] = offset
            plane = vtkPlane()
            plane.SetOrigin(*origin)
            plane.SetNormal(*normal)
        names = ["cad", "highlight", *self._overlay_actors]
        for name in names:
            actor = self.plotter.renderer.actors.get(name)
            if actor is None:
                continue
            mapper = actor.GetMapper()
            mapper.RemoveAllClippingPlanes()
            if plane is not None:
                mapper.AddClippingPlane(plane)
            if name == "cad":
                if plane is None:
                    actor.SetBackfaceProperty(None)
                else:
                    inside = vtkProperty()
                    inside.SetColor(0.62, 0.64, 0.7)
                    inside.SetAmbient(0.55)
                    inside.SetDiffuse(0.4)
                    actor.SetBackfaceProperty(inside)

    def set_tally_overlays(self, overlays: list[dict]) -> None:
        """Draw tallies over the model, without moving the camera.

        Each overlay is a dict with a ``name``, an ``rgb`` colour and either a
        ``box`` (the ``MeshGrid`` of a mesh tally, rectilinear or cylindrical,
        drawn as the translucent faces and lines of its voxels) or ``solids``
        (solid indices, drawn in the colour over the solids of a cell tally).
        """
        self._overlays = list(overlays)
        self._apply_overlays()
        self.plotter.render()

    def _apply_overlays(self) -> None:
        for name in self._overlay_actors:
            self.plotter.remove_actor(name, render=False)
        self._overlay_actors = []
        for k, overlay in enumerate(self._overlays):
            colour = [c / 255 for c in overlay["rgb"]]
            if overlay.get("box") is not None:
                self._draw_mesh_overlay(k, overlay["box"], colour)
            elif overlay.get("solids"):
                self._draw_solids_overlay(k, overlay["solids"], colour)
        self._apply_clip()

    def _draw_mesh_overlay(self, k: int, mesh, colour) -> None:
        if mesh.is_cylindrical:
            surface, wire = self._cylinder_surfaces(mesh)
        else:
            surface = self._rectilinear_surface(mesh)
            wire = surface
        faces, lines = f"tally_{k}_faces", f"tally_{k}_lines"
        self.plotter.add_mesh(
            surface,
            color=colour,
            opacity=0.12,
            lighting=False,
            name=faces,
            pickable=False,
            show_scalar_bar=False,
            reset_camera=False,
        )
        self.plotter.add_mesh(
            wire,
            color=colour,
            style="wireframe",
            line_width=1,
            opacity=0.7,
            lighting=False,
            name=lines,
            pickable=False,
            show_scalar_bar=False,
            reset_camera=False,
        )
        self._overlay_actors += [faces, lines]

    def _rectilinear_surface(self, mesh):
        """The surface of a rectilinear mesh: its voxels when there are few
        enough, otherwise just its box."""
        n = mesh.shape
        # the faces of the box carry the voxel lines: drawing every voxel of a
        # fine mesh in 3D would be far too much
        faces_per_side = (n[0] * n[1] + n[1] * n[2] + n[0] * n[2]) * 2
        if faces_per_side <= MAX_DRAWN_FACE_CELLS:
            grid = pv.RectilinearGrid(*mesh.edges)
            try:
                return grid.extract_surface(algorithm="dataset_surface")
            except TypeError:  # older pyvista has no algorithm keyword
                return grid.extract_surface()
        lower, upper = mesh.bounds()
        return pv.Box(bounds=(lower[0], upper[0], lower[1], upper[1], lower[2], upper[2]))

    def _cylinder_surfaces(self, mesh):
        """The outer surface of a cylindrical mesh (curved, from many short
        straight pieces) and its bin boundaries as lines."""
        r_edges, h_edges, t_edges = mesh.edges
        # a bin of the angle is an arc, so each is drawn from short pieces
        pieces = np.concatenate(
            [
                np.linspace(a, b, max(2, math.ceil(math.degrees(b - a) / ARC_DEGREES) + 1))[:-1]
                for a, b in zip(t_edges[:-1], t_edges[1:])
            ]
            + [t_edges[-1:]]
        )
        shell = replace(
            mesh,
            edges=(r_edges[[0, -1]], h_edges[[0, -1]], pieces),
        ).corner_points()
        surface = pv.StructuredGrid(shell[..., 0], shell[..., 1], shell[..., 2])
        try:
            surface = surface.extract_surface(algorithm="dataset_surface")
        except TypeError:
            surface = surface.extract_surface()

        # the lines: an arc round the axis at each radius and height, and the
        # radial and axial lines at each angle
        axis, first, second = mesh.basis()

        def point(r, h, t):
            return (
                mesh.origin
                + np.multiply.outer(h, axis)
                + np.multiply.outer(r * np.cos(t), first)
                + np.multiply.outer(r * np.sin(t), second)
            )

        r_lines = _thin(r_edges)
        h_lines = _thin(h_edges)
        t_lines = _thin(t_edges)
        paths = []
        for r in r_lines:
            for h in h_lines:
                paths.append(point(r, h, pieces))
        for t in t_lines:
            for h in h_lines:
                paths.append(point(np.array([r_edges[0], r_edges[-1]]), h, t))
            for r in r_lines:
                paths.append(point(r, np.array([h_edges[0], h_edges[-1]]), t))
        points = np.concatenate(paths)
        cells = []
        start = 0
        for path in paths:
            cells.append([len(path), *range(start, start + len(path))])
            start += len(path)
        wire = pv.PolyData(points)
        wire.lines = np.concatenate(cells)
        return surface, wire

    def _draw_solids_overlay(self, k: int, solids: list[int], colour) -> None:
        if self._polydata is None:
            return
        mask = np.zeros(self._colours.shape[0], dtype=bool)
        mask[np.asarray(solids, dtype=int)] = True
        if self._visible is not None:
            mask &= self._visible
        cells = np.flatnonzero(mask[self._mesh.solid_ids])
        if cells.size == 0:
            return
        name = f"tally_{k}_solids"
        actor = self.plotter.add_mesh(
            self._polydata.extract_cells(cells),
            color=colour,
            opacity=0.55,
            name=name,
            pickable=False,
            show_scalar_bar=False,
            reset_camera=False,
        )
        # over the coincident triangles of the model
        mapper = actor.GetMapper()
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-1.0, -1.0)
        self._overlay_actors.append(name)

    def fit(self) -> None:
        self.plotter.reset_camera()
        self.plotter.render()

    def view_axis(self, axis: int) -> None:
        """Look along an axis."""
        [self.plotter.view_yz, self.plotter.view_xz, self.plotter.view_xy][axis]()

    # ----------------------------------------------------------------- drawing

    def _visible_mesh(self) -> pv.DataSet | None:
        if self._polydata is None:
            return None
        if self._visible is None:
            return self._polydata
        cells = np.flatnonzero(self._visible[self._mesh.solid_ids])
        if cells.size == 0:
            return None
        return self._polydata.extract_cells(cells)

    def _redraw(self, reset_camera: bool = False) -> None:
        self.plotter.remove_actor("cad", render=False)
        mesh = self._visible_mesh()
        if mesh is not None:
            mesh.cell_data["rgb"] = self._colours[np.asarray(mesh.cell_data["sid"])]
            self.plotter.add_mesh(
                mesh,
                scalars="rgb",
                rgb=True,
                name="cad",
                opacity=self._opacity,
                show_scalar_bar=False,
                pickable=True,
                lighting=True,
                reset_camera=False,
            )
        self._draw_highlight()
        self._draw_section()
        self._apply_clip()
        if any(o.get("solids") for o in self._overlays):
            # the solids of a cell tally follow what is shown
            self._apply_overlays()
        if reset_camera:
            self.plotter.reset_camera()
        self.plotter.render()

    def _draw_highlight(self) -> None:
        self.plotter.remove_actor("highlight", render=False)
        if self._polydata is None or not self._highlight:
            return
        mask = np.zeros(self._colours.shape[0], dtype=bool)
        mask[np.asarray(self._highlight, dtype=int)] = True
        if self._visible is not None:
            mask &= self._visible
        cells = np.flatnonzero(mask[self._mesh.solid_ids])
        if cells.size == 0:
            return
        actor = self.plotter.add_mesh(
            self._polydata.extract_cells(cells),
            color=[c / 255 for c in HIGHLIGHT_RGB],
            name="highlight",
            pickable=False,
            show_scalar_bar=False,
            reset_camera=False,
        )
        # draw on top of the coincident triangles of the model
        mapper = actor.GetMapper()
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -2.0)

    def _draw_section(self) -> None:
        self.plotter.remove_actor("section", render=False)
        if self._section is None:
            return
        axis, offset, bbox = self._section
        if bbox is None:
            return
        centre = [
            (bbox[0] + bbox[1]) / 2,
            (bbox[2] + bbox[3]) / 2,
            (bbox[4] + bbox[5]) / 2,
        ]
        centre[axis] = offset
        normal = [0.0, 0.0, 0.0]
        normal[axis] = 1.0
        sizes = [bbox[1] - bbox[0], bbox[3] - bbox[2], bbox[5] - bbox[4]]
        size = 1.1 * max(sizes[i] for i in range(3) if i != axis)
        plane = pv.Plane(center=centre, direction=normal, i_size=size, j_size=size)
        self.plotter.add_mesh(
            plane,
            color="#3b82f6",
            opacity=0.18,
            name="section",
            pickable=False,
            show_edges=True,
            edge_color="#2563eb",
            reset_camera=False,
        )

    # ------------------------------------------------------------------ picking

    def _event_position(self) -> tuple[int, int]:
        # pyvista passes the interactor style, not the interactor, to some
        # observers, so read the position from the interactor itself
        return self.plotter.iren.interactor.GetEventPosition()

    def _on_press(self, _obj, _event) -> None:
        self._press_position = self._event_position()

    def _pick(self, x: int, y: int) -> int:
        """Solid under a screen position, -1 for none."""
        if self._picker.Pick(x, y, 0, self.plotter.renderer) == 0:
            return -1
        dataset = self._picker.GetDataSet()
        cell = self._picker.GetCellId()
        if dataset is None or cell < 0:
            return -1
        sid = dataset.GetCellData().GetArray("sid")
        return -1 if sid is None else int(sid.GetValue(cell))

    def _on_release(self, _obj, _event) -> None:
        if self._press_position is None:
            return
        x0, y0 = self._press_position
        x1, y1 = self._event_position()
        self._press_position = None
        if abs(x1 - x0) > 3 or abs(y1 - y0) > 3:
            return  # it was a rotation, not a click
        index = self._pick(x1, y1)
        if index >= 0:
            self.solid_picked.emit(index)

    def _on_right_press(self, _obj, _event) -> None:
        self._right_press_position = self._event_position()

    def _on_right_release(self, _obj, _event) -> None:
        if self._right_press_position is None:
            return
        x0, y0 = self._right_press_position
        x1, y1 = self._event_position()
        self._right_press_position = None
        if abs(x1 - x0) > 3 or abs(y1 - y0) > 3:
            return  # it was a zoom, not a click
        index = self._pick(x1, y1)
        pos = QCursor.pos()
        # show the menu once VTK has finished with the mouse event
        QTimer.singleShot(0, lambda: self.context_requested.emit(index, pos))

    def close(self) -> bool:
        self.plotter.close()
        return super().close()
