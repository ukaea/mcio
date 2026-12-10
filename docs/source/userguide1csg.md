# Building CSG models

```{warning}
MCIO uses MCNP default units: cm for length, MeV for energy etc.
```

## Writing using CSG

### Import modules

```python
# import the classes for CSG model creation and writing
from mcio.surface import XPlane, YPlane, ZPlane, SphereAtOrigin
from mcio.material import Material
from mcio.cell import Cell
from mcio.source import Point, SourceEnergyDistribution
from mcio.tally import VolumeFluenceTally, PulseHeightTally, RectilinearFluenceMesh
from mcio.mcnp import MCNPRunParameters
from mcio.model import Model
```

### Volumes

The constructive solid geometry (CSG) method uses 2D geometric surfaces such as planes, spheres, cylinders, cones and tori, to bound a 3D space.

First we must define 2D geometric surfaces and then convert these into a half-space using the '+' or '-' operations to denote which side of the surface we would like to bound with. 

Secondly we combine these half spaces using boolean operations, either the intersection "&" operator to find common space between two or more 3D volumes, or the union "|" operator which merges the two volumes. 

The example below will create a cube which we will later fill with water, a void space surrounding the cube and a graveyard volume outside of the sphere.

```python
# create surfaces for a cube
surf_x_min = XPlane(x0=-10)
surf_x_max = XPlane(x0=10)
surf_y_min = YPlane(y0=-10)
surf_y_max = YPlane(y0=10)
surf_z_min = ZPlane(z0=-10)
surf_z_max = ZPlane(z0=10)
surf_sphere = SphereAtOrigin(radius=100.0)

# combine surfaces using half space and boolean operations
vol_cube = +surf_x_min & -surf_x_max \
         & +surf_y_min & -surf_y_max \
         & +surf_z_min & -surf_z_max

# we can take the inverse using the ~ operation before a volume or half-space
vol_void = -surf_sphere & ~vol_cube

# define a graveyard
vol_graveyard = +surf_sphere
```

### Materials

Materials are defined by a density and a composition of either elements or isotopes. We can specify weight or atom fractions for these compositions. The elements will be expanded using the NIST natural compositions.

```python
# create a material for water
mat_water = Material(1.0,                            # set density to 1 g/cc
                     {'H': 2, 'O': 1},               # set atom fraction
                     name='light water',             # give the material a name (optional)
                     density_unit='g/cm3',           # set the units of the density
                     fraction_type='ao')             # set the fraction type, either ao for atom or wo for weight
```
### Cells

```python
# cells
cell_cube = Cell(volume=vol_cube, material=mat_water, name='cube', comment='cube to be tallied')
cell_void = Cell(volume=vol_void, name='void')
cell_graveyard = Cell(volume=vol_graveyard, name='graveyard', graveyard=True)
```

### Sources

```python
# source
energy_distribution = SourceEnergyDistribution([1, 2, 3], [0.1, 0.5, 0.4])
source = Point(energy=energy_distribution)
```

### Tallies

The native tallies which are included in mcio, and their mappings to MCNP and OpenMC, are:

| MCIO Tally            | MCNP Tally Mapping | OpenMC Score Mapping    |
|-----------------------|--------------------|-------------------------|
| SurfaceCurrent        | F1 (Total Current) | 'current' (Net Current) |
| SurfaceFluenceTally   | F2                 | 'flux'                  |
| VolumeFluenceTally    | F4                 | 'flux'                  |
| EnergyDepositionTally | F6                 | 'heating'               |
| PulseHeightTally      | F8                 | 'pulse-height'          |
| RectilinearFluenceMesh | FMESH4 (rectilinear) | 'flux' on a regular or rectilinear mesh |
| FluenceCylindricalMeshTally | FMESH4 (cylindrical) | 'flux' on a cylindrical mesh |

```{warning}
The tallies are in their default forms in each radiation transport code and each code may not handle the tallies equivalently. Notably, for the 'SurfaceCurrent' tally,  MCNP tallies the total current crossing the surface while OpenMC tallies the net current crossing the surface. Equivalence between the tallies can be obtained but that is left to the user. Energies must be input in MeV.
```

Dose conversion factors can be added to tallies, see the below example. The interpolation between energies and dose coefficients can be 'log-log' (MCNP default), 'log-linear', 'linear-log' or 'linear-linear' (OpenMC default). For OpenMC additional options are available: 'histogram', 'quadratic' or 'cubic'. Refer to the respective documentation for more information. Energies must be in MeV.

```python
# tallies
tally_fluence_cell_dose = VolumeFluenceTally(cells=[cell_cube], 
                                             comment='cube cell fluence with dose conversion factor (arb. units)', 
                                             dose_conversion_factors=[[5, 10, 20], [0.15, 0.30, 0.45]])

tally_pulse_height = PulseHeightTally(cells=[cell_cube], comment='cube cell pulse height', energies=[0.1, 0.2, 0.3])

mesh_tally_fluence = RectilinearFluenceMesh(x_min=-100, x_max=100, x_bins=40,
                                            y_min=-100, y_max=100, y_bins=40,
                                            z_min=-100, z_max=100, z_bins=40)

tallies = [tally_fluence_cell_dose,
           tally_pulse_height,
           mesh_tally_fluence]
```

#### Mesh tallies

Fluence can be tallied on a rectilinear (Cartesian) mesh with `RectilinearFluenceMesh`, or on a cylindrical mesh with `FluenceCylindricalMeshTally`. Both are written as an MCNP `FMESH` card and as an OpenMC mesh tally. Lengths are in cm and energies in MeV, and `energies`, `particles`, `comment` and `dose_conversion_factors` can be set as for the other tallies.

For a rectilinear mesh the lower corner of the mesh is `x_min`, `y_min`, `z_min`. Along each axis the mesh is divided into one or more coarse intervals which end at the (absolute) values given in `x_max`, `y_max` and `z_max`. The numbers in `x_bins`, `y_bins` and `z_bins` are the number of equal bins in each coarse interval, as for the MCNP `IMESH`/`IINTS`, `JMESH`/`JINTS` and `KMESH`/`KINTS` entries. A single value gives a single interval and a list gives several, for example a finer mesh near the origin:

```python
# 20 bins in x from -100 to -10, and then 90 bins from -10 to 100
mesh_tally_graded = RectilinearFluenceMesh(x_min=-100, x_max=[-10, 100], x_bins=[20, 90],
                                           y_min=-100, y_max=100, y_bins=40,
                                           z_min=-100, z_max=100, z_bins=40)
```

A mesh which covers a bounding box, with a margin on every side, can be made with `RectilinearFluenceMesh.from_bounding_box(bounding_box, resolution, extension)`.

For a cylindrical mesh the centre of the base of the cylinder is `x0`, `y0`, `z0` and the direction of its axis is `axis` (MCNP `AXS`, along z by default). The radius is measured from the axis, the height along the axis from the base, and the angle from the direction `vector` (MCNP `VEC`, along x by default, which must not be parallel to `axis`). Angles are anticlockwise looking down the axis towards the base. As for the rectilinear mesh, `radial_max`, `height_max` and `theta_max` are the upper bounds of the coarse intervals in each direction and `radial_bins`, `height_bins` and `theta_bins` are the numbers of bins in each of them. The radial intervals start at the axis and the height intervals at the base. The angles are in radians, up to a full turn of 2 pi, which MCIO converts to the fractions of a turn which MCNP requires.

```python
import math
from mcio.tally import FluenceCylindricalMeshTally

# a cylinder of radius 50 cm and height 200 cm, with its base centred on z = -100 cm,
# split into 10 radial, 40 height and 12 angular bins
mesh_tally_cylinder = FluenceCylindricalMeshTally(x0=0, y0=0, z0=-100,
                                                  radial_max=50, radial_bins=10,
                                                  height_max=200, height_bins=40,
                                                  theta_max=math.tau, theta_bins=12)
```

```{warning}
OpenMC cylindrical meshes cannot be rotated. They always have their axis along z and measure their angles from the x axis, so a `FluenceCylindricalMeshTally` with a different `axis` or `vector` can be written for MCNP but raises an exception when it is written for OpenMC.
```

There are some tally features which are specific to MCNP and OpenMC which can be set separately. For MCNP these are cell and surface flagging, tally multipliers, tally divisors and dose interpolation. For OpenMC there is dose interpolation (more to be added to MCIO in future). Examples of how to define them are shown below. Note that if a single value is set as the tally divisor (as in the example) then that value will be applied to all cell/surfaces in the tally, otherwise a list can be supplied for the divisors.

```python
# MCNP tally features
tally_fluence_cell_dose.mcnp.cell_flags = [cell_void]
tally_fluence_cell_dose.mcnp.surface_flags = [surf_sphere]
tally_fluence_cell_dose.mcnp.multiplier = 2
tally_fluence_cell_dose.mcnp.tally_divisor = 1
tally_fluence_cell_dose.mcnp.dose_interpolation = 'log-linear'

# OpenMC tally features
tally_fluence_cell_dose.openmc_params.dose_interpolation = 'histogram'
```

### MCNP parameters

Optionally, we can control the MCNP run parameters using an MCNPRunParameters instance, which allows us to set all of the usual mode, physics, cut, stop and nps/prdmp cards.

This is not required, as this will be generated by default.

```python
mcnp_rp = MCNPRunParameters(xsdir='/path/to/your/xsdir',
                            nps=1e6,
                            cut_parameters={'neutron': {'t': 1.0e33, 'e': 1.0e-3}},
                            physics_cards=['neutron', 'photon', 'electron'],
                            modes=['neutron', 'photon', 'electron'],
                            stop_tallies={tally_fluence_cell_dose: 0.02})
```

### Model

```python
model = Model(cells=[cell_cube, cell_void, cell_graveyard],
              source=source,
              mcnp_run_parameters=mcnp_rp,
              tallies=tallies)

model.write_mcnp('example_1_mcnp.i')
model.write_openmc('example_1_openmc')
```

### CSG-to-CAD

MCIO can convert CSG into cadquery-ocp TopoDS_Solid objects, which can be saved
to step files or manipulated with the OCP or CadQuery package. 

The following example creates a cuboid with rounded corners and arrays
of hollow tubes along the x, y and z axis, then saves the solid to a STEP file.

```python
import mcio

# surfaces
surf_x_plane_min = mcio.surface.XPlane(x0=-50)
surf_x_plane_max = mcio.surface.XPlane(x0=50)
surf_y_plane_min = mcio.surface.YPlane(y0=-50)
surf_y_plane_max = mcio.surface.YPlane(y0=50)
surf_z_plane_min = mcio.surface.ZPlane(z0=-50)
surf_z_plane_max = mcio.surface.ZPlane(z0=50)

surf_sphere = mcio.surface.Sphere(radius=60)
surf_graveyard = mcio.surface.Sphere(radius=100)

# volumes
vol = +surf_x_plane_min & -surf_x_plane_max & \
      +surf_y_plane_min & -surf_y_plane_max & \
      +surf_z_plane_min & -surf_z_plane_max & \
      -surf_sphere

for y in range(-15, 16, 10):
    for z in range(-15, 16, 10):
        surf_cylinder = mcio.surface.CylinderParallelToXAxis(y0=y, z0=z, radius=1.0)
        vol = vol & +surf_cylinder
        
for x in range(-15, 16, 10):
    for z in range(-15, 16, 10):
        surf_cylinder = mcio.surface.CylinderParallelToYAxis(x0=x, z0=z, radius=1.0)
        vol = vol & +surf_cylinder

for x in range(-15, 16, 10):
    for y in range(-15, 16, 10):
        surf_cylinder = mcio.surface.CylinderParallelToZAxis(x0=x, y0=y, radius=1.0)
        vol = vol & +surf_cylinder

# save volume to step
step_file_writer = mcio.ocpfilereadwrite.STEPFileWriter()
step_file_writer.add_solid(vol.ocp_solid(), 'solid_from_csg', rgb=(255,255,0))
step_file_writer.write('model.stp')

# cells
cell_main_body = mcio.cell.Cell(volume=vol)
cell_void = mcio.cell.Cell(volume=~vol & -surf_graveyard)
cell_graveyard = mcio.cell.Cell(volume=+surf_graveyard, graveyard=True)

# model 
model = mcio.model.Model(cells=[cell_main_body, cell_void, cell_graveyard])
model.write_mcnp('my_model.i')
model.write_openmc('my_openmc_model')
```
