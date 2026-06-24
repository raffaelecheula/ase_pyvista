# -------------------------------------------------------------------------------------
# IMPORTS
# -------------------------------------------------------------------------------------

import numpy as np
import pyvista as pv
from ase import Atoms
from ase.data import covalent_radii
from ase.data.colors import jmol_colors

# -------------------------------------------------------------------------------------
# PLOT ATOMS WITH PYVISTA
# -------------------------------------------------------------------------------------

def plot_atoms_with_pyvista(
    atoms: Atoms,
    scale_radii: float = 0.90,
    draw_cell: bool = False,
    draw_bonds: bool = False,
    draw_surfaces: bool = True,
    draw_sites: bool = False,
    bonds: list = None,
    sites: dict = None,
    grid_values: np.ndarray = None,
    grid_points: np.ndarray = None,
    isosurfaces: list = [0.1],
    smooth_shading: bool = True,
    silhouette: dict = {},
    line_width: int = 2,
    draw_pbc_bonds: bool = True,
    kwargs_sphere: dict = {},
    kwargs_cell: dict = {},
    kwargs_bonds: dict = {},
    kwargs_sites: dict = {},
    kwargs_surfaces: dict = {},
    save_images: bool = False,
    views: list = ["tilted"],
    tilt_coeff: float = 0.3,
    window_size: tuple = None,
    filename: str = "plot_{}.png",
    scale_images: float = 10.0,
    transparent_background: bool = True,
):
    """
    Plot atoms and optional isosurfaces using PyVista.
    """
    # Update silhouette for image saving.
    if save_images is True:
        line_width = line_width * scale_images
    # Prepare plotter.
    plotter = pv.Plotter(off_screen=True if save_images else False)
    plotter.enable_parallel_projection()
    # Plot atoms.
    plot_atoms(
        atoms=atoms,
        plotter=plotter,
        scale_radii=scale_radii,
        smooth_shading=smooth_shading,
        silhouette=silhouette,
        line_width=line_width,
        kwargs_sphere=kwargs_sphere,
    )
    # Plot cell.
    if draw_cell is True and atoms.cell.volume > 0.0:
        plot_cell(
            atoms=atoms,
            plotter=plotter,
            smooth_shading=smooth_shading,
            kwargs_cell=kwargs_cell,
        )
    # Plot bonds.
    if draw_bonds is True and bonds is not None:
        plot_bonds(
            atoms=atoms,
            bonds=bonds,
            plotter=plotter,
            silhouette=silhouette,
            line_width=line_width,
            smooth_shading=smooth_shading,
            kwargs_bonds=kwargs_bonds,
            draw_pbc_bonds=draw_pbc_bonds,
        )
    # Plot sites.
    if draw_sites is True:
        plot_sites(
            plotter=plotter,
            sites=sites,
            smooth_shading=smooth_shading,
            kwargs_sites=kwargs_sites,
        )
    # Plot surfaces.
    if draw_surfaces is True:
        plot_surfaces(
            plotter=plotter,
            grid_values=grid_values,
            grid_points=grid_points,
            isosurfaces=isosurfaces,
            smooth_shading=smooth_shading,
            kwargs_surfaces=kwargs_surfaces,
        )
    # Show plotter.
    plotter.view_xy()
    if save_images is True:
        save_views(
            plotter=plotter,
            filename=filename,
            views=views,
            tilt_coeff=tilt_coeff,
            window_size=window_size,
            scale_images=scale_images,
            transparent_background=transparent_background,
        )
    else:
        plotter.show()
    # Return plotter.
    return plotter

# -------------------------------------------------------------------------------------
# SAVE VIEWS
# -------------------------------------------------------------------------------------

def save_views(
    plotter: pv.Plotter,
    filename: str = "plot_{}.png",
    views: list = ["tilted"],
    tilt_coeff: float = 0.3,
    window_size: tuple = None,
    scale_images: float = 10.0,
    transparent_background: bool = True,
):
    """
    Save views from an existing plotter.
    """
    views_dict = {
        "x": plotter.view_yz,
        "y": plotter.view_xz,
        "z": plotter.view_xy,
        "tilted": lambda: plotter.view_vector((0, -1, tilt_coeff), viewup=(0, 0, 1)),
    }
    for axis in views:
        views_dict[axis]()
        plotter.screenshot(
            filename=filename.format(axis),
            window_size=window_size,
            scale=scale_images,
            transparent_background=transparent_background,
        )

# -------------------------------------------------------------------------------------
# PLOT SITES
# -------------------------------------------------------------------------------------

def plot_sites(
    plotter: pv.Plotter,
    sites: dict,
    smooth_shading: bool = True,
    kwargs_sites: dict = {},
) -> list:
    """
    Plot adsorption sites as small spheres.
    """
    if not sites:
        return []
    kwargs_sites = {
        "radius": 0.2,
        "theta_resolution": 30,
        "phi_resolution": 30,
        **kwargs_sites,
    }
    radius = kwargs_sites.pop("radius")
    colors = {
        "top": (0.10, 0.60, 0.90),
        "bridge": (0.90, 0.50, 0.10),
        "hollow": (0.30, 0.80, 0.30),
        **kwargs_sites.pop("colors", {}),
    }
    actors = []
    for key, color in colors.items():
        points = sites.get(key, None)
        if points is None or len(points) == 0:
            continue
        pdata = pv.PolyData(np.array(points))
        sphere = pv.Sphere(radius=radius, **kwargs_sites)
        mesh = pdata.glyph(scale=False, orient=False, geom=sphere)
        actor = plotter.add_mesh(
            mesh=mesh,
            color=color,
            smooth_shading=smooth_shading,
        )
        actors.append(actor)
    return actors

# -------------------------------------------------------------------------------------
# PLOT ATOMS
# -------------------------------------------------------------------------------------

def plot_atoms(
    atoms: Atoms,
    plotter: pv.Plotter,
    scale_radii: float = 0.90,
    smooth_shading: bool = True,
    silhouette: dict = {},
    line_width: int = 2,
    kwargs_sphere: dict = {},
) -> list:
    """
    Plot atoms using PyVista.
    """
    # Update default kwargs.
    kwargs_sphere = {"theta_resolution": 50, "phi_resolution": 50, **kwargs_sphere}
    if silhouette is not None:
        silhouette = {"color": "black", "line_width": line_width, **silhouette}
    # Create points for atoms.
    positions = atoms.get_positions()
    points = pv.PolyData(positions)
    radii = np.array([covalent_radii[aa.number] for aa in atoms]) * scale_radii
    points.point_data["radius"] = radii
    points.point_data["colors"] = np.array([jmol_colors[aa.number] for aa in atoms])
    # Create sphere glyphs.
    sphere = pv.Sphere(radius=1.0, **kwargs_sphere)
    sphere_mesh = points.glyph(scale="radius", orient=False, geom=sphere)
    # Create atoms actor.
    atoms_actor = plotter.add_mesh(
        mesh=sphere_mesh,
        scalars="colors",
        rgb=True,
        smooth_shading=smooth_shading,
        silhouette=silhouette,
    )
    # Return actor.
    return atoms_actor

# -------------------------------------------------------------------------------------
# PLOT CELL
# -------------------------------------------------------------------------------------

def plot_cell(
    atoms: Atoms,
    plotter: pv.Plotter,
    origin: tuple = (0, 0, 0),
    smooth_shading: bool = True,
    kwargs_cell: dict = {},
    kwargs_tubes: dict = {},
) -> pv.Actor:
    """
    Plot the unit cell wireframe.
    """
    # Update default kwargs.
    kwargs_cell = {"color": "black", **kwargs_cell}
    kwargs_tubes = {"radius": 0.03, "n_sides": 16, **kwargs_tubes}
    # Get cell vectors.
    aa, bb, cc = np.array(atoms.cell)
    # Create corner points.
    corners = np.array([[0] * 3, aa, bb, cc, aa + bb, aa + cc, bb + cc, aa + bb + cc])
    corners = corners + np.array(origin)
    # Create cell lines.
    edges = [
        (0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 4),
        (2, 6), (3, 5), (3, 6), (4, 7), (5, 7), (6, 7),
    ]
    lines = np.array([[2, ii, jj] for ii, jj in edges])
    cell_lines = pv.PolyData(corners, lines=lines)
    # Create cell tubes mesh.
    cell_mesh = cell_lines.tube(**kwargs_tubes)
    # Create cell actor.
    cell_actor = plotter.add_mesh(
        mesh=cell_mesh,
        smooth_shading=smooth_shading,
        **kwargs_cell,
    )
    # Return actor.
    return cell_actor

# -------------------------------------------------------------------------------------
# PLOT BONDS
# -------------------------------------------------------------------------------------

def plot_bonds(
    atoms: Atoms,
    bonds: list,
    plotter: pv.Plotter,
    silhouette: dict = {},
    line_width: int = 2,
    smooth_shading: bool = True,
    kwargs_tubes: dict = {},
    kwargs_bonds: dict = {},
    draw_pbc_bonds: bool = True,
) -> pv.Actor:
    """
    Plot bonds between atoms.
    """
    if bonds is None or len(bonds) == 0:
        return None
    # Update default kwargs.
    kwargs_tubes = {"radius": 0.1, "n_sides": 24, **kwargs_tubes}
    if silhouette is not None:
        silhouette = {"color": "black", "line_width": line_width, **silhouette}
    # Prepare bond segments.
    positions = atoms.get_positions()
    pbc_enabled = bool(np.any(atoms.pbc))
    # Cache colors per atom to avoid repeated lookups.
    atom_colors = np.array([jmol_colors[aa.number] for aa in atoms])
    # Collect half-bond segments with per-segment colors.
    segments = []
    colors = []
    for ii, jj in bonds:
        pos_i = positions[ii]
        pos_j = positions[jj]
        if pbc_enabled is False:
            vec_ij = pos_j - pos_i
        else:
            vec_ij = atoms.get_distance(ii, jj, mic=True, vector=True)
            if not np.allclose(vec_ij, pos_j - pos_i) and not draw_pbc_bonds:
                continue
        segments.append((pos_i, pos_i + 0.5 * vec_ij))
        colors.append(atom_colors[ii])
        segments.append((pos_j, pos_j - 0.5 * vec_ij))
        colors.append(atom_colors[jj])
    # Build a single PolyData line set for all segments.
    n_segments = len(segments)
    points = np.empty((n_segments * 2, 3), dtype=float)
    lines = np.empty((n_segments, 3), dtype=np.int64)
    for ii, (pos_a, pos_b) in enumerate(segments):
        aa = 2 * ii
        bb = aa + 1
        points[aa] = pos_a
        points[bb] = pos_b
        lines[ii] = (2, aa, bb)
    # Create bond lines.
    bond_lines = pv.PolyData(points, lines=lines)
    bond_lines.point_data["colors"] = np.repeat(np.array(colors), 2, axis=0)
    # Create bonds tubes mesh.
    bonds_mesh = bond_lines.tube(**kwargs_tubes)
    bonds_mesh = bonds_mesh.compute_normals(
        auto_orient_normals=True,
        consistent_normals=True,
        split_vertices=False,
    )
    # Create bonds actor.
    bonds_actor = plotter.add_mesh(
        mesh=bonds_mesh,
        scalars="colors",
        rgb=True,
        smooth_shading=smooth_shading,
        silhouette=silhouette,
        **kwargs_bonds,
    )
    # Return actor.
    return bonds_actor

# -------------------------------------------------------------------------------------
# PLOT SURFACES
# -------------------------------------------------------------------------------------

def plot_surfaces(
    plotter: pv.Plotter,
    grid_values: np.ndarray,
    grid_points: np.ndarray,
    isosurfaces: list = [0.1],
    smooth_shading: bool = True,
    kwargs_surfaces: dict = {},
) -> pv.Actor:
    """
    Plot surfaces from grid data.
    """
    if grid_values is None or grid_points is None or len(isosurfaces) == 0:
        return None
    # Update default kwargs.
    kwargs_surfaces = {"opacity": 0.5, "color": "orange", **kwargs_surfaces}
    # Create StructuredGrid.
    xx = grid_points[:, 0].reshape(grid_values.shape, order="F")
    yy = grid_points[:, 1].reshape(grid_values.shape, order="F")
    zz = grid_points[:, 2].reshape(grid_values.shape, order="F")
    volume = pv.StructuredGrid(xx, yy, zz)
    volume.point_data["values"] = grid_values.ravel()
    # Create surfaces mesh.
    surfaces_mesh = volume.contour(
        isosurfaces=isosurfaces,
        method="contour",
    )
    # Create surfaces actor.
    surfaces_actor = plotter.add_mesh(
        mesh=surfaces_mesh,
        smooth_shading=smooth_shading,
        **kwargs_surfaces,
    )
    # Return actor.
    return surfaces_actor

# -------------------------------------------------------------------------------------
# END
# -------------------------------------------------------------------------------------
