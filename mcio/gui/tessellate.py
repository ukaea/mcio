"""Triangle meshes of the solids, for the 3D view and the CAD outline on a slice.

All the solids are meshed at once (in parallel) and written to one binary STL
by OCCT, which is far quicker than reading the triangles face by face in
Python. The number of triangles of each solid, counted in the same face order
OCCT writes them, gives the solid index of every triangle.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

import numpy as np
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.StlAPI import StlAPI_Writer
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape

_STL_RECORD = np.dtype(
    [("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")]
)


@dataclass
class Mesh:
    """Triangle soup of all the solids.

    Attributes
    ----------
    vertices : np.ndarray
        (n_triangles, 3, 3) float32 corners of each triangle.
    solid_ids : np.ndarray
        (n_triangles,) int32 solid index of each triangle.
    """

    vertices: np.ndarray
    solid_ids: np.ndarray

    @property
    def n_triangles(self) -> int:
        return int(self.solid_ids.size)

    def save(self, path: os.PathLike) -> None:
        np.savez(path, vertices=self.vertices, solid_ids=self.solid_ids)

    @classmethod
    def load(cls, path: os.PathLike) -> Mesh:
        with np.load(path) as data:
            return cls(vertices=data["vertices"], solid_ids=data["solid_ids"])


def _triangle_count(shape: TopoDS_Shape) -> int:
    """Triangles in the faces of a meshed shape, in the order StlAPI writes them."""
    n = 0
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face_s(explorer.Current())
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)
        if triangulation is not None:
            n += triangulation.NbTriangles()
        explorer.Next()
    return n


def _read_binary_stl(path: os.PathLike) -> np.ndarray:
    """(n, 3, 3) triangle corners of a binary STL file."""
    with open(path, "rb") as f:
        f.read(80)
        n = int(np.frombuffer(f.read(4), dtype="<u4")[0])
        records = np.fromfile(f, dtype=_STL_RECORD, count=n)
    return records["vertices"]


def default_deflection(bounding_box_diagonal: float) -> float:
    """Linear deflection for meshing a model of a given size."""
    return max(bounding_box_diagonal * 5e-4, 1e-3)


def tessellate_solids(
    solids: list[TopoDS_Shape],
    linear_deflection: float,
    angular_deflection: float = 0.5,
    clean: bool = True,
) -> Mesh:
    """Mesh solids and return all their triangles, tagged with the solid index.

    Parameters
    ----------
    solids : list[TopoDS_Shape]
        Solids to mesh, in solid index order.
    linear_deflection : float
        Maximum distance between the mesh and the surface (model units).
    angular_deflection : float, optional
        Maximum angle between neighbouring triangles (radians), by default 0.5
    clean : bool, optional
        Remove the triangulations from the solids afterwards, so they are not
        stored when the solids are serialised, by default True

    Returns
    -------
    Mesh
        The triangles of all the solids.
    """
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for solid in solids:
        builder.Add(compound, solid)

    BRepMesh_IncrementalMesh(
        compound, linear_deflection, False, angular_deflection, True
    )

    counts = np.array([_triangle_count(s) for s in solids], dtype=np.int64)

    folder = tempfile.mkdtemp(prefix="mcio_gui_")
    path = os.path.join(folder, "mesh.stl")
    try:
        writer = StlAPI_Writer()
        writer.ASCIIMode = False
        writer.Write(compound, path)
        vertices = _read_binary_stl(path)
    finally:
        try:
            os.remove(path)
            os.rmdir(folder)
        except OSError:
            pass

    if vertices.shape[0] != counts.sum():
        raise RuntimeError(
            f"mesh has {vertices.shape[0]} triangles but the solids have "
            f"{counts.sum()}, cannot assign triangles to solids"
        )
    solid_ids = np.repeat(np.arange(len(solids), dtype=np.int32), counts)

    if clean:
        BRepTools.Clean_s(compound)

    return Mesh(vertices=vertices.astype(np.float32), solid_ids=solid_ids)
