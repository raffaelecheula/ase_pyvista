# -------------------------------------------------------------------------------------
# IMPORTS
# -------------------------------------------------------------------------------------

from ase_pyvista.plot import plot_atoms_with_pyvista
from ase_pyvista.utilities import get_bonds, gaussian_density_grid

# -------------------------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------------------------

def main():
    
    # Create a Pt(211) surface.
    from ase.build import fcc111, fcc211
    atoms = fcc211("Pt", size=(6, 4, 4), vacuum=10.0)

    # Compute density grid.
    grid_values, grid_points = gaussian_density_grid(
        atoms=atoms,
        grid_shape=(50, 50, 50),
        scale=5.0,
        cutoff_factor=4.0,
    )

    # Compute bonds.
    bonds = get_bonds(atoms=atoms, skin=0.1)

    # Plot atoms and grid.
    plotter = plot_atoms_with_pyvista(
        atoms=atoms,
        scale_radii=0.90,
        bonds=bonds,
        draw_cell=True,
        draw_bonds=True,
        draw_surfaces=True,
        draw_sites=False,
        grid_values=grid_values,
        grid_points=grid_points,
        isosurfaces=[0.10, 0.01],
        line_width=2,
        draw_pbc_bonds=False,
        save_images=False,
        filename="plot_{}.png",
    )

# -------------------------------------------------------------------------------------
# IF NAME MAIN
# -------------------------------------------------------------------------------------

if __name__ == "__main__":
    import timeit
    start = timeit.default_timer()
    main()
    print(f"Execution time: {timeit.default_timer() - start:.2f} [s]")

# -------------------------------------------------------------------------------------
# END
# -------------------------------------------------------------------------------------
