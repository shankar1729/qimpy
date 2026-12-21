from __future__ import annotations

import torch

from qimpy import rc


class WignerSeitz:
    """Wigner-Seitz cell / Brillouin zone of lattice in real / reciprocal space."""

    v_basis: torch.Tensor  # Input basis vectors in real-space or reciprocal space
    edges: torch.Tensor  # Edges of Wigner-Seitz lattice (indices into vertices)
    vertices: torch.Tensor  # Vertices of Wigner-Seitz lattice (Cartesian coords)
    faces: torch.Tensor  # Face centers of Wigner-Seitz lattice (Cartesian coords)
    faces_reduced: torch.Tensor  # Inversion-reduced version of `faces`
    tol: float  # Relative error threshold in detecting geometric properties
    _boundary_shifts: torch.Tensor | None  #: Cached lattice shifts for boundary ties

    def __init__(self, v_basis: torch.Tensor, tol: float = 1e-6) -> None:
        """Initialize Wigner-Seitz lattice.

        Parameters
        ----------
        v_basis
            Basis vectors (i.e. lattice vectors in real-space or reciprocal space)
        """

        self.v_basis = v_basis
        self.tol = tol
        self.faces = get_grid(v_basis, tol)  # initial guess

        # Down-select to planes that lie on WS boundary:
        touch_ws = torch.where(self.boundary_distance(0.5 * self.faces) < tol)[0]
        self.faces = self.faces[touch_ws]

        # Down-select to WS faces with finite area:
        finite_area = self.plane_count(0.5 * self.faces) == 1
        self.faces = self.faces[finite_area]  # must be only faces with 0 distance
        n_faces = len(self.faces)
        assert 6 <= n_faces <= 14
        assert n_faces % 2 == 0

        # Find unique faces upto inversion:
        errors, i_opposite = (self.faces[:, None] + self.faces).norm(dim=-1).min(dim=0)
        assert torch.all(errors < tol)
        i_self = torch.arange(n_faces, device=v_basis.device)
        i_reduced = torch.where(i_opposite < i_self)[0]
        assert len(i_reduced) * 2 == n_faces
        self.faces_reduced = self.faces[i_reduced]

        # Compute vertices by 3-way intersection of planes
        i_face_triplets = get_combinations(n_faces, 3)
        Lhs = 0.5 * self.faces[i_face_triplets]  # n_triplets x 3 x 3
        intersect = torch.abs(torch.linalg.det(Lhs)) > tol
        Lhs = Lhs[intersect]
        rhs = Lhs.square().sum(dim=-1)
        vertices = torch.linalg.solve(Lhs, rhs)

        # Down-select vertices to WS boundary:
        on_boundary = torch.abs(self.boundary_distance(vertices)) < tol
        vertices = vertices[on_boundary]
        vertices = weld_points(vertices, tol)
        self.vertices = vertices
        n_vertices = len(vertices)

        # Find edges of WS boundary:
        i_vertex_pairs = get_combinations(n_vertices, 2).to(v_basis.device)
        edge_midpoints = vertices[i_vertex_pairs].mean(dim=1)
        on_boundary = self.plane_count(edge_midpoints) == 2
        edges = i_vertex_pairs[on_boundary]
        self.edges = edges
        self._boundary_shifts = None

    def get_plane_distance(self, r):
        """Signed distance of r from each perpendicular bisector plane from 0->faces."""
        bgrid_mag = torch.linalg.norm(self.faces, axis=-1)
        bgrid_hat = self.faces / bgrid_mag[:, None]  # outward normal of the planes
        return r @ bgrid_hat.T - 0.5 * bgrid_mag

    def boundary_distance(self, r):
        """Distance to WS boundary for Cartesian coords in last axis of `r`.
        Result is negative for points inside and positive outside."""
        return torch.max(self.get_plane_distance(r), dim=-1)[0]

    def plane_count(self, r):
        """Number of planes each point in `r` is on."""
        on_plane = torch.abs(self.get_plane_distance(r)) < self.tol
        return torch.count_nonzero(on_plane, dim=-1)

    def wrap(self, r: torch.Tensor, tol: float = 1.0e-8) -> torch.Tensor:
        """Wrap Cartesian `r` to equivalent points within Wigner-Seitz cell."""
        r = r.clone()  # modified in-place below
        changed = True
        while changed:
            changed = False
            for face in self.faces_reduced:
                # equation of plane given by plane . r == 1 (r in Cartesian coords):
                plane = face * (2 / face.square().sum())
                r_dot_f = r @ plane
                outside = r_dot_f.abs() > (1 + tol)
                if not torch.any(outside):
                    continue
                r[outside] -= (0.5 * (1 + r_dot_f[outside][..., None])).floor() * face
                changed = True
        return r

    def wrap_symmetrized(
        self, r: torch.Tensor, tol: float = 1.0e-8
    ) -> tuple[
        torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None
    ]:
        """Wrap `r` to Wigner-Seitz cell, resolving equivalent boundary images.
        Returns `(r_ws, bdy_idx, r_bdy, w_bdy)` where `r_ws` has shape `r.shape`,
        `bdy_idx` indexes flattened boundary points (or `None` if no boundary points),
        `r_bdy` has shape `(n_bdy, n_shifts, 3)`, and `w_bdy` averages tied images."""
        r_ws = self.wrap(r, tol=tol)
        r_flat = r_ws.reshape(-1, 3)
        bdy_idx = torch.where(self.boundary_distance(r_flat) >= -self.tol)[0]
        if not bdy_idx.numel():
            return r_ws, None, None, None

        if self._boundary_shifts is None:
            R_lim = 2.0 * self.circum_radius() + self.tol
            n_max = torch.ceil(R_lim * torch.linalg.inv(self.v_basis).norm(dim=1)).to(
                torch.int
            )
            axes = [
                torch.arange(-int(n), int(n) + 1, device=self.v_basis.device)
                for n in n_max.tolist()
            ]
            n_grid = (
                torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
                .reshape(-1, 3)
                .to(self.v_basis.dtype)
            )
            shifts = n_grid @ self.v_basis.T
            self._boundary_shifts = shifts[shifts.norm(dim=-1) <= R_lim]

        r_b = r_flat[bdy_idx]
        r_bdy = r_b[:, None, :] - self._boundary_shifts[None, :, :]
        d_sq = r_bdy.square().sum(dim=-1)
        min_d_sq = d_sq.min(dim=-1, keepdim=True)[0]
        tie_mask = d_sq <= (min_d_sq + 1.0e-10 * min_d_sq + 1.0e-12)
        w_bdy = tie_mask.to(r.dtype) / tie_mask.sum(dim=-1, keepdim=True)
        return r_ws, bdy_idx, r_bdy, w_bdy

    def wrap_mesh(
        self, indices: torch.Tensor, shape: torch.Tensor, tol: float = 1.0e-8
    ) -> torch.Tensor:
        """Wrap `indices` of mesh with `shape`` within Wigner-Seitz cell."""
        r = (indices / shape) @ self.v_basis.T  # Original Cartesian coordinates
        r_reduced = self.wrap(r, tol)  # Wrap to WS
        x_reduced = r_reduced @ torch.linalg.inv(self.v_basis).T  # to fractional coords
        return (shape * x_reduced).round().to(dtype=torch.int)  # to mesh coords

    def in_radius(self, i_axis: int = -1) -> float:
        """Calculate radius of in-sphere of Wigner-Seitz cell if `i_axis` < 0.
        Otherwise, calculate radius of in-circle perpendicular to dimension `i_axis`.
        """
        faces = self.faces_reduced
        if i_axis >= 0:
            axis = self.v_basis[:, i_axis]
            faces = faces[(faces @ axis).abs() < self.tol]
        return 0.5 * faces.norm(dim=-1).min().item()

    def circum_radius(self, i_axis: int = -1) -> float:
        """Calculate radius of circum-sphere of Wigner-Seitz cell if `i_axis` < 0.
        Otherwise, calculate radius of circum-circle perpendicular to `i_axis`.
        """
        vertices = self.vertices
        if i_axis >= 0:
            axis_hat = self.v_basis[:, i_axis]
            axis_hat = axis_hat / axis_hat.norm()
            vertices = vertices - (vertices @ axis_hat)[:, None] * axis_hat[None, :]
        return vertices.norm(dim=-1).max().item()

    def plot_boundary(self, ax, style: str = "k") -> None:
        """Visualize boundary on `ax` (must have 3D projection)."""
        edges = rc.to_np(self.edges)
        vertices = rc.to_np(self.vertices)
        for edge in edges:
            ax.plot(*vertices[edge].T, style)


def get_combinations(N: int, p: int) -> torch.Tensor:
    """Return unique p-tuple indices upto N (N_C_p x p array)."""
    i_single = torch.arange(N)
    i_tuples = torch.stack(torch.meshgrid(*([i_single] * p), indexing="ij")).reshape(
        p, -1
    )
    unique = torch.all(torch.less(i_tuples[:-1], i_tuples[1:]), dim=0)
    return i_tuples.T[unique]


def weld_points(points: torch.Tensor, tol: float) -> torch.Tensor:
    """Return unique points based on distance < tol from N x d tensor."""
    distances = torch.linalg.norm(points[:, None] - points[None, :], dim=-1)
    lowest_equivalent_index = torch.argmax(torch.where(distances < tol, 1, 0), dim=0)
    _, inverse, counts = torch.unique(
        lowest_equivalent_index, return_inverse=True, return_counts=True
    )
    # Compute the centroid of each set of equivalent vertices:
    points_uniq = torch.zeros((len(counts), points.shape[-1]), device=points.device)
    points_uniq.index_add_(0, inverse, points)  # sum equivalent coordinates
    points_uniq *= (1.0 / counts)[:, None]  # convert to mean
    return points_uniq


def get_grid(v_basis: torch.Tensor, tol: float) -> torch.Tensor:
    """Return grid containing linear combinations of basis vectors sufficient
    to cover Wigner-Seitz cell"""
    # Find maximum radius of sphere within parallelopiped from basis lattice vectors
    combinations = torch.tensor(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
        ],
        device=v_basis.device,
        dtype=v_basis.dtype,
    )  # TODO: check if these combinations suffice for any lattice angles
    Rmax = (v_basis @ combinations.T).norm(dim=0).max().item()
    # This sphere should be within shape_min in each direction
    # Therefore shape_min >= Rmax * (R^-1 or G^-1)
    shape_min = Rmax * torch.linalg.inv(v_basis).norm(dim=0)
    shape_min = torch.ceil(shape_min).to(torch.int)

    # Identify which lattice vectors are perpendicular to others
    overlap = v_basis.T @ v_basis
    overlap.fill_diagonal_(0.0)  # ignore self overlaps
    overlap_max, _ = torch.abs(overlap).max(dim=0)
    is_ortho = torch.less(overlap_max, tol)

    # Create individual grids:
    i_grids = []
    for shape_i, is_ortho_i in zip(shape_min.tolist(), is_ortho.tolist()):
        if is_ortho_i:
            shape_i = 1  # minimum grid suffices if orthogonal
        i_grids.append(torch.arange(-shape_i, shape_i + 1, device=v_basis.device))

    # Create net grids:
    i_grid = torch.stack(torch.meshgrid(*i_grids, indexing="ij"), dim=-1).flatten(0, -2)
    not_origin = torch.abs(i_grid).sum(dim=-1) > 0.0
    i_grid = i_grid[not_origin].to(v_basis.dtype)
    return i_grid @ v_basis.T
