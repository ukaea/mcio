"""The CAD structure tree, built from the structure paths of the solids."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TreeNode:
    """A node of the structure tree.

    Attributes
    ----------
    name : str
        Name of the assembly node, or of the solid for a leaf.
    children : list[TreeNode]
        Child nodes, in the order first seen in the STEP file.
    solid_index : int | None
        Index of the solid for a leaf, None for an assembly node.
    """

    name: str
    children: list[TreeNode] = field(default_factory=list)
    solid_index: int | None = None
    _child_by_name: dict[str, TreeNode] = field(default_factory=dict, repr=False)

    @property
    def is_solid(self) -> bool:
        return self.solid_index is not None

    def child(self, name: str) -> TreeNode:
        """The assembly child with a name, created if it does not exist."""
        node = self._child_by_name.get(name)
        if node is None:
            node = TreeNode(name)
            self._child_by_name[name] = node
            self.children.append(node)
        return node

    def solid_indices(self) -> list[int]:
        """Indices of all the solids at or below this node."""
        out: list[int] = []
        stack = [self]
        while stack:
            node = stack.pop()
            if node.solid_index is not None:
                out.append(node.solid_index)
            stack.extend(reversed(node.children))
        return out

    def count(self) -> int:
        """Number of solids at or below this node."""
        return len(self.solid_indices())


def build_tree(
    structures: list[list[str] | None], root_name: str = "model"
) -> TreeNode:
    """Build the structure tree of a model.

    The last name of each structure path is the solid itself, the names before
    it are the assembly nodes above it.

    Parameters
    ----------
    structures : list[list[str] | None]
        Structure path of each solid, in solid index order.
    root_name : str, optional
        Name of the root node, by default "model"

    Returns
    -------
    TreeNode
        Root node of the tree.
    """
    root = TreeNode(root_name)
    for index, path in enumerate(structures):
        path = [p for p in (path or []) if p is not None]
        node = root
        for name in path[:-1]:
            node = node.child(str(name))
        solid_name = str(path[-1]) if path else f"solid {index + 1}"
        node.children.append(TreeNode(solid_name, solid_index=index))

    # a single top level node (usually the file name) is shown as the root, as
    # is a single child with the same name as its parent
    first = True
    while (
        len(root.children) == 1
        and not root.children[0].is_solid
        and root.children[0].children
        and (first or root.children[0].name == root.name)
    ):
        root = root.children[0]
        first = False
    return root
