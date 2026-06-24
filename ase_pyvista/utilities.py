# -------------------------------------------------------------------------------------
# IMPORTS
# -------------------------------------------------------------------------------------

import numpy as np
import pyvista as pv
from itertools import product
from ase import Atoms
from ase.data import covalent_radii

# -------------------------------------------------------------------------------------
# GET BONDS
# -------------------------------------------------------------------------------------

def get_bonds(
    atoms: Atoms,
    skin: float = 0.2,
):
    """
    Get bonds between atoms based on covalent radii.
    """
    from ase.neighborlist import build_neighbor_list
    nlist = build_neighbor_list(
        atoms=atoms,
        skin=skin,
        self_interaction=False,
        bothways=True,
    )
    bonds = []
    for aa in range(len(atoms)):
        for bb in nlist.get_neighbors(aa)[0]:
            if bb > aa:
                bonds.append([int(aa), int(bb)])
    # Return bonds.
    return bonds

# -------------------------------------------------------------------------------------
# GAUSSIAN DENSITY GRID SIMPLE
# -------------------------------------------------------------------------------------

def gaussian_density_grid_simple(
    atoms: Atoms,
    grid_shape: tuple = (50, 50, 50),
    scale: float = 10.0,
):
    """
    Compute a Gaussian density grid for the given atoms.
    """
    # Get grid points.
    uu = np.linspace(0, 1, grid_shape[0], endpoint=False)
    vv = np.linspace(0, 1, grid_shape[1], endpoint=False)
    ww = np.linspace(0, 1, grid_shape[2], endpoint=False)
    mesh = np.meshgrid(uu, vv, ww, indexing="ij")
    cell = atoms.get_cell(complete=True)
    xx, yy, zz = np.tensordot(np.stack(mesh, -1), cell, axes=1).T
    grid_points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    # Build positions including periodic images.
    sigmas = np.array([covalent_radii[aa.number] for aa in atoms])
    shifts = [[-1, 0, 1] if atoms.pbc[ii] else [0] for ii in range(3)]
    translations = list(product(*shifts))
    # Get translated positions.
    positions = atoms.get_scaled_positions(wrap=True)
    positions_pbc = np.vstack([
        np.dot(positions + translate, cell) for translate in translations
    ])
    sigmas = np.tile(sigmas, len(translations))
    # Get squared distances.
    distances = positions_pbc[:, None, :] - grid_points[None, :, :]
    distances_squared = np.einsum("ijk,ijk->ij", distances, distances)
    # Get Gaussian contributions.
    values = scale * np.exp(-distances_squared / sigmas[:, None])
    # Sum over atoms and clip values.
    grid_values = values.sum(axis=0).reshape(grid_shape)
    grid_values = np.clip(a=grid_values, a_min=0, a_max=1)
    # Return grid values and points.
    return grid_values, grid_points

# -------------------------------------------------------------------------------------
# GAUSSIAN DENSITY GRID
# -------------------------------------------------------------------------------------

def gaussian_density_grid(
    atoms: Atoms,
    grid_shape: tuple = (50, 50, 50),
    scale: float = 10.0,
    cutoff_factor: float = 4.0,
):
    """
    Compute a Gaussian density grid for the given atoms using spatial binning.
    """
    # Get grid points.
    uu = np.linspace(0, 1, grid_shape[0], endpoint=False)
    vv = np.linspace(0, 1, grid_shape[1], endpoint=False)
    ww = np.linspace(0, 1, grid_shape[2], endpoint=False)
    mesh = np.meshgrid(uu, vv, ww, indexing="ij")
    cell = atoms.get_cell(complete=True)
    xx, yy, zz = np.tensordot(np.stack(mesh, -1), cell, axes=1).T
    grid_points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    # Build positions including periodic images.
    sigmas = np.array([covalent_radii[aa.number] for aa in atoms])
    shifts = [[-1, 0, 1] if atoms.pbc[ii] else [0] for ii in range(3)]
    translations = list(product(*shifts))
    positions = atoms.get_scaled_positions(wrap=True)
    positions_pbc = np.vstack([
        np.dot(positions + translate, cell) for translate in translations
    ])
    sigmas = np.tile(sigmas, len(translations))
    # Prepare cutoff radii.
    cutoff_radii = cutoff_factor * sigmas
    # Build spatial bins for grid points.
    grid_min = grid_points.min(axis=0)
    grid_max = grid_points.max(axis=0)
    bin_size = float(np.max(cutoff_radii))
    inv_bin_size = 1.0 / bin_size
    n_bins = np.maximum(1, np.ceil((grid_max - grid_min) * inv_bin_size).astype(int))
    # Assign grid points to bins.
    coords = np.floor((grid_points - grid_min) * inv_bin_size).astype(int)
    coords = np.minimum(np.maximum(coords, 0), n_bins - 1)
    bin_id = coords[:, 0] + n_bins[0] * (coords[:, 1] + n_bins[1] * coords[:, 2])
    order = np.argsort(bin_id)
    bin_id_sorted = bin_id[order]
    unique_bins, start_idx, counts = np.unique(
        bin_id_sorted,
        return_index=True,
        return_counts=True,
    )
    n_bins_total = int(n_bins[0] * n_bins[1] * n_bins[2])
    bin_start = np.full(n_bins_total, -1, dtype=int)
    bin_count = np.zeros(n_bins_total, dtype=int)
    bin_start[unique_bins] = start_idx
    bin_count[unique_bins] = counts
    # Accumulate values.
    grid_values = np.zeros(grid_points.shape[0], dtype=float)
    # Loop over atoms.
    for position, sigma, radius in zip(positions_pbc, sigmas, cutoff_radii):
        # Find neighboring bins.
        atom_bin = np.floor((position - grid_min) * inv_bin_size).astype(int)
        #atom_bin = np.minimum(np.maximum(atom_bin, 0), n_bins - 1)
        delta_bins = int(np.ceil(radius * inv_bin_size))
        x0 = max(atom_bin[0] - delta_bins, 0)
        x1 = min(atom_bin[0] + delta_bins, n_bins[0] - 1)
        y0 = max(atom_bin[1] - delta_bins, 0)
        y1 = min(atom_bin[1] + delta_bins, n_bins[1] - 1)
        z0 = max(atom_bin[2] - delta_bins, 0)
        z1 = min(atom_bin[2] + delta_bins, n_bins[2] - 1)
        radius_sq = radius * radius
        for bx in range(x0, x1 + 1):
            for by in range(y0, y1 + 1):
                for bz in range(z0, z1 + 1):
                    bid = bx + n_bins[0] * (by + n_bins[1] * bz)
                    start = bin_start[bid]
                    if start < 0:
                        continue
                    count = bin_count[bid]
                    idx = order[start:start + count]
                    diff = grid_points[idx] - position
                    dist_sq = np.einsum("ij,ij->i", diff, diff)
                    mask = dist_sq <= radius_sq
                    if not np.any(mask):
                        continue
                    idx = idx[mask]
                    dist_sq = dist_sq[mask]
                    grid_values[idx] += scale * np.exp(-dist_sq / sigma)
    # Sum over atoms and clip values.
    grid_values = grid_values.reshape(grid_shape)
    grid_values = np.clip(a=grid_values, a_min=0, a_max=1)
    # Return grid values and points.
    return grid_values, grid_points

# -------------------------------------------------------------------------------------
# FIND ADSORPTION SITES
# -------------------------------------------------------------------------------------

def find_adsorption_sites(
    atoms: Atoms,
    grid_values: np.ndarray,
    grid_points: np.ndarray,
    isovalue: float = 0.5,
    isovalue_inner: float = None,
    surface_tol: float = 2.0,
    site_height: float = 0.0,
    top_radius_factor: float = 1.2,
    top_spacing: float = 0.75,
    max_top_per_atom: int = 3,
    bridge_cutoff_factor: float = 1.2,
    hollow_cutoff_factor: float = 1.2,
    min_site_sep: float = 0.5,
):
    """
    Find top sites by partitioning the isosurface by nearest surface atom.
    """
    from scipy.spatial import cKDTree
    # Build isosurface mesh.
    xx = grid_points[:, 0].reshape(grid_values.shape, order="F")
    yy = grid_points[:, 1].reshape(grid_values.shape, order="F")
    zz = grid_points[:, 2].reshape(grid_values.shape, order="F")
    volume = pv.StructuredGrid(xx, yy, zz)
    volume.point_data["values"] = grid_values.ravel()
    surface = volume.contour(isosurfaces=[isovalue], method="contour")
    # Build inner isosurface for direction estimation.
    if isovalue_inner is None:
        isovalue_inner = max(isovalue * 0.8, np.min(grid_values))
    surface_inner = volume.contour(isosurfaces=[isovalue_inner], method="contour")
    # Compute surface normals.
    surface = surface.compute_normals(
        point_normals=True,
        cell_normals=False,
        auto_orient_normals=True,
        consistent_normals=True,
    )
    surface_points = surface.points
    surface_normals = surface.point_data["Normals"]
    inner_points = surface_inner.points

    # De-duplicate points with a simple distance filter.
    def filter_by_min_distance(points, min_sep):
        if min_sep <= 0 or len(points) == 0:
            return points
        kept = []
        for pt in points:
            if all(np.linalg.norm(pt - kk) >= min_sep for kk in kept):
                kept.append(pt)
        return kept

    # Get surface directions from the outer/inner isosurface pair.
    def compute_surface_dirs(points, normals, inner):
        tree = cKDTree(inner)
        idx = tree.query(points)[1]
        dirs = points - inner[idx]
        norms = np.linalg.norm(dirs, axis=1)
        dirs = dirs / norms[:, None]
        bad = ~np.isfinite(dirs).all(axis=1)
        if np.any(bad):
            dirs[bad] = np.array(normals)[bad]
        return dirs

    # Identify surface atoms as those close to the isosurface.
    atom_positions = atoms.get_positions()
    tree = cKDTree(surface_points)
    distances, _ = tree.query(atom_positions)
    surface_mask = np.abs(distances) <= surface_tol
    surface_indices = np.where(surface_mask)[0]

    # Compute surface directions at the isosurface points.
    tree = cKDTree(inner_points)
    idx = tree.query(surface_points)[1]
    dirs = surface_points - inner_points[idx]
    norms = np.linalg.norm(dirs, axis=1)
    surface_dirs = dirs / norms[:, None]

    # Partition surface points by nearest surface atom.
    tree = cKDTree(atom_positions[surface_indices])
    labels = tree.query(surface_points)[1]

    top_sites = []
    for ii in range(len(surface_indices)):
        mask = labels == ii
        if not np.any(mask):
            continue
        centroid = surface_points[mask].mean(axis=0)
        #direction = surface_dirs[mask].mean(axis=0)
        #direction = direction / np.linalg.norm(direction)
        #idx = surface.find_closest_point(centroid)
        #top_sites.append(surface_points[idx] + site_height * direction)

        patch_points = surface_points[mask]
        patch_dirs = surface_dirs[mask]
        dist_to_centroid = np.linalg.norm(patch_points - centroid, axis=1)
        jj = np.argmin(dist_to_centroid)
        site = patch_points[jj]
        direction = patch_dirs[jj]
        top_sites.append(site + site_height * direction)

    #top_sites = filter_by_min_distance(top_sites, min_site_sep)

    return {
        "surface_atoms": surface_indices,
        "top": np.array(top_sites),
        "bridge": np.empty((0, 3)),
        "hollow": np.empty((0, 3)),
    }

# -------------------------------------------------------------------------------------
# END
# -------------------------------------------------------------------------------------
