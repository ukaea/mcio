"""Materials of the solids: loaded from a materials json with MCIO's own rules
(as ``mcio decompose -m``), then changed per solid in the GUI.

A material can be swapped for another from the json, or for a copy of one with a
different density, composition or name. The copies keep the original's other
settings (MCNP libraries, S(a,b) cards) and get their own material numbers.

The materials and the assignments are kept in the cache as ``materials.json``.
They are put on the decomposed cells (``Cell.material``) when the model is
numbered or exported; the decomposition itself does not depend on them.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DENSITY_UNITS = ["g/cm3", "g/cc", "atoms/barn-cm"]
FRACTION_TYPES = ["ao", "wo"]


def copy_material(material: Any) -> Any:
    """An independent copy of an MCIO material."""
    from mcio.material import Material

    return Material.from_dict(material.to_dict())


def material_label(material: Any, key: str | None = None) -> str:
    """Short description of a material: name, number and density."""
    if material is None:
        return "void"
    name = material.name or key or "material"
    number = f"m{material.number} " if material.number is not None else ""
    return f"{number}{name} ({material.density:g} {material.density_unit})"


@dataclass
class MaterialAssignments:
    """The materials available and the material of each solid.

    Attributes
    ----------
    source : str | None
        The materials json loaded, if any.
    method : str | None
        How the json is keyed: ``"rgb"`` (solid colour) or ``"label"`` (``_mN_``
        in the structure).
    materials : dict[str, Material]
        Available materials by key: the json's keys, then ``custom_N`` for the
        copies made in the GUI.
    assigned : dict[int, str | None]
        Material key of each solid, None for void. Solids not in it have no
        material (void).
    """

    source: str | None = None
    method: str | None = None
    materials: dict[str, Any] = field(default_factory=dict)
    assigned: dict[int, str | None] = field(default_factory=dict)

    # ------------------------------------------------------------- persistence

    @classmethod
    def load(cls, path: os.PathLike) -> MaterialAssignments:
        """Read the assignments kept in a cache (empty if there are none)."""
        path = Path(path)
        if not path.exists():
            return cls()
        from mcio.material import Material

        data = json.loads(path.read_text())
        return cls(
            source=data.get("source"),
            method=data.get("method"),
            materials={
                k: Material.from_dict(v) for k, v in data.get("materials", {}).items()
            },
            assigned={int(k): v for k, v in data.get("assigned", {}).items()},
        )

    def save(self, path: os.PathLike) -> None:
        data = {
            "source": self.source,
            "method": self.method,
            "materials": {k: m.to_dict() for k, m in self.materials.items()},
            "assigned": {str(k): v for k, v in sorted(self.assigned.items())},
        }
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        os.replace(tmp, path)

    # --------------------------------------------------------------- assigning

    def load_json(
        self, json_path: os.PathLike, solids: list[Any], decom_params: Any
    ) -> dict[str, int]:
        """Load a materials json and assign its materials to the solids, as
        ``mcio decompose -m`` would. Copies made earlier are kept.

        Parameters
        ----------
        json_path : os.PathLike
            Materials json, keyed by rgb colour or ``mN`` label.
        solids : list[SolidInfo]
            The solids, with their colour and structure.
        decom_params : DecompositionParameters
            Parameters used by MCIO's lookup.

        Returns
        -------
        dict[str, int]
            Number of solids given a material, made void, and not found.
        """
        from mcio.material import _material_lookup, _materials_from_json

        method, materials = _materials_from_json(str(json_path))
        key_of = {id(m): k for k, m in materials.items()}
        customs = {k: m for k, m in self.materials.items() if k.startswith("custom_")}
        self.source = str(Path(json_path).resolve())
        self.method = method
        self.materials = {**materials, **customs}
        self.assigned = {}
        counts = {"assigned": 0, "void": 0, "not found": 0}
        for solid in solids:
            red, green, blue = solid.rgb if solid.rgb is not None else (-1, -1, -1)
            try:
                material = _material_lookup(
                    method,
                    red,
                    green,
                    blue,
                    list(solid.structure),
                    materials,
                    decom_params,
                )
            except Exception:  # noqa: BLE001 - counted, the solid stays void
                counts["not found"] += 1
                continue
            if material is None:
                self.assigned[solid.index] = None
                counts["void"] += 1
            else:
                self.assigned[solid.index] = key_of[id(material)]
                counts["assigned"] += 1
        return counts

    def assign(self, indices: list[int], key: str | None) -> None:
        """Give some solids a material (None makes them void)."""
        if key is not None and key not in self.materials:
            raise KeyError(f"no material {key}")
        for i in indices:
            self.assigned[int(i)] = key

    def add_copy(
        self,
        base_key: str | None,
        name: str,
        density: float,
        density_unit: str,
        composition: dict[str, float],
        fraction_type: str,
    ) -> str:
        """Add a copy of a material with a new name, density and composition.

        Returns
        -------
        str
            Key of the new material.
        """
        from mcio.material import Material

        if base_key is not None:
            material = copy_material(self.materials[base_key])
        else:
            material = Material()
        material.name = name
        material.density = float(density)
        material.density_unit = density_unit
        material.composition = {k: float(v) for k, v in composition.items()}
        material.fraction_type = fraction_type
        material.number = self._next_number()
        material.__post_init__()  # checks the units, clears cached data
        # check the material can be written before keeping it
        _ = material.mcnp_card.as_string
        n = 1
        while f"custom_{n}" in self.materials:
            n += 1
        key = f"custom_{n}"
        self.materials[key] = material
        return key

    def _next_number(self) -> int:
        numbers = [m.number for m in self.materials.values() if m.number is not None]
        return max(numbers, default=0) + 1

    # ----------------------------------------------------------------- reading

    def key_of(self, index: int) -> str | None:
        return self.assigned.get(index)

    def material_of(self, index: int) -> Any:
        """The material of a solid, None for void."""
        key = self.assigned.get(index)
        return None if key is None else self.materials.get(key)

    def label_of(self, index: int) -> str:
        return material_label(self.material_of(index), self.key_of(index))

    def label_of_key(self, key: str | None) -> str:
        """Short description of a material by its key."""
        return material_label(None if key is None else self.materials.get(key), key)

    def labels(self) -> list[tuple[str, str]]:
        """(key, label) of every material, json ones first, by number."""
        return sorted(
            ((k, material_label(m, k)) for k, m in self.materials.items()),
            key=lambda kv: (
                kv[0].startswith("custom_"),
                self.materials[kv[0]].number or 0,
                kv[1],
            ),
        )

    def apply(self, results: dict[int, Any]) -> None:
        """Put the materials on the decomposed cells."""
        for index, result in results.items():
            if result.cell is not None:
                result.cell.material = self.material_of(index)
