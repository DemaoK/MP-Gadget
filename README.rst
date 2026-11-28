MP-Gadget
=========

Massively Parallel Cosmological SPH Simulation Software - MP-Gadget.

An out of date source code browser may be found here:
`Source code browser <https://mp-gadget.github.io/MP-Gadget/classes.html>`_


Description
-----------

This version of Gadget is derived from main P-Gadget / Gadget-2, with the gravity solver algorithm from Gadget-4.
It is the source code used to run the BlueTides and ASTRID simulations (http://bluetides-project.org).
MP-Gadget requires GSL and a C compiler with OpenMP 4.5 support.

The infrastructure is heavily reworked. As a summary:

- A better PM solver for long range force with Pencil FFT.
- A better Tree solver with faster threading and less redundant code.
- Hierarchical gravity timestepping following Gadget-4.
- A better Domain decomposition that scales to half a million cores.
- A easier to use IO module with a Python binding.
- A more intuitive parameter file parser with schema and docstrings.
- A cleaner code base with less conditional compilation flags.

Physics models:

- Pressure Entropy SPH and Density Entropy SPH
- Radiation background in the expansion
- Massive neutrinos
- Dark energy
- ICs have species dependent density and velocity transfer functions
- Generic halo tracer particle seeding
- Various wind feedback and blackhole feedback models
- Various star formation criteria
- Primordial and metal cooling using updated recombination rates from the Sherwood simulation.
- Helium reionization
- Fluctuating UV background

Installation
------------

First time users:

.. code:: bash

    git clone https://github.com/MP-Gadget/MP-Gadget.git
    cd MP-Gadget
    make -j

The Makefile will automatically copy Options.mk.example to Options.mk. The default compile flags are appropriate for a linux using gcc, but may not be optimal.
We will need gsl. On HPC systems with the modules command,
usually it can be loaded with

.. code:: bash

    module load gsl

    env | grep GSL  # check if GSL path is reasonable

On a common PC/Linux system, refer to your package vendor how to
install gsl and gsl-devel.

If you wish to perform compile-time customisation (to, eg, change optimizations or use different compilers), you need an Options.mk file. The initial defaults are stored in Options.mk.example.

For other systems you should use the customised Options.mk file in the
platform-options directory. For example, for Stampede 2 you should do:

.. code:: bash

    cp platform-options/Options.mk.stampede2 Options.mk

For generic intel compiler based clusters, start with platform-options/Options.mk.icc

Compile-time options may be set in Options.mk. The remaining compile time options are generally only useful for development or debugging. All science options are set using a parameter file at runtime.

- DEBUG which enables various internal code consistency checks for debugging.
- VALGRIND which if set disables the internal memory allocator and allocates memory from the system. This is required for debugging memory allocation errors with valgrind of the address sanitizer.
- NO_OPENMP_SPINLOCK uses the OpenMP default locking routines. These are often much slower than the default pthread spinlocks. However, they are necessary for Mac, which does not provide pthreads.
- EXCUR_REION enables the excursion set reionization model.
- USE_CFITSIO enables the output of lenstools compatible potential planes using cfitsio,
- SIDM enables scattering of equal-mass type-1 dark matter particles.
- SIDMDEBUG adds SIDM conservation checks, detailed timers and counters; use with SIDM.

If compilation fails with errors related to the GSL, you may also need to set the GSL_INC or GSL_LIB variables in Options.mk to the filesystem path containing the GSL headers and libraries.

To run a N-Body sim, use IC files with no gas particles.

Now we are ready to build

.. code:: bash

    make -j

In the end, we will have 2 binaries:

.. code::

    ls gadget/MP-Gadget genic/MP-GenIC

1. MP-Gadget is the main simulation program.

2. MP-GenIC is the initial condition generator.

Config Files
------------

Most options are configured at runtime with options in the config files.
The meaning of these options are documented in the params.c files in
the gadget/ and genic/ subdirectories.

Usage
-----

Find examples in examples/.

- dm-only : Dark Matter only
- lya : Lyman Alpha only
- hydro : hydro
- small : hydro with low resolution
- `sidm-cosmological <examples/sidm-cosmological/validate_dm_small.py>`_ : SIDM validation using the native dm-small example

Control number of threads with `OMP_NUM_THREADS`. Generally the code is faster with more threads per rank, up to hardware limits. On Frontera we run optimally with 28 threads, the number of cpus per hardware socket.

Self-interacting dark matter
---------------------------

Add ``OPT += -DSIDM`` to ``Options.mk`` and build with the usual compiler
flags. For development diagnostics also add ``OPT += -DSIDMDEBUG``.
At runtime, ``SIDMOn = 1`` requires ``SplitGravityTimestepsOn = 1``,
``TreeGravOn = 1`` and ``ForceEqualTimesteps = 0``. SIDM uses separate source
clocks within the existing split-gravity framework and a single kernel
over equal-mass type-1 neighbors. Other species do not scatter.

=========================  =======  ===========================================
Parameter                  Default  Meaning
=========================  =======  ===========================================
SIDMOn                     0        Enable scattering
vdSIDMOn                   0        Enable velocity-dependent cross section
sigma0                     0        Cross section per unit mass, cm²/g
wTurn                      0        Turnover speed, km/s; positive if vdSIDMOn=1
SIDMNeighbors              38       Support neighbor rank, excluding self
SIDMDirectedProbability    0.1      Directed trial probability bound, (0,1]
SIDMTransportFraction      0.1      Relative-motion step fraction, (0,0.25]
=========================  =======  ===========================================

``SIDMDirectedProbability`` also limits future source exposure. Pairs whose
accumulated exposure exceeds the trial bound use multiple trials. Restart
snapshots must be synchronized PM outputs: the solver flushes all source
intervals before writing them. With the runtime finder enabled, use the
matching complete PIG as described below.

The native ``dm-small`` helper can exercise both modules. It uses
``SIDMDirectedProbability=0.5``, ``SIDMTransportFraction=0.2``, 38 neighbors,
``vdSIDMOn=1``, ``sigma0=147.1`` and ``wTurn=120`` as test settings; these
do not change the code defaults above. From a built checkout:

.. code:: bash

    python examples/sidm-cosmological/validate_dm_small.py --workdir build/dm-small-sidm --mode prepare
    python examples/sidm-cosmological/validate_dm_small.py --workdir build/dm-small-sidm --mode release --binary gadget/MP-Gadget --halo-finder
    python examples/sidm-cosmological/validate_dm_small.py --workdir build/dm-small-sidm --mode release --name restart --binary gadget/MP-Gadget --halo-finder --restart-from build/dm-small-sidm/release/output/PART_001

The helper needs Python with NumPy, SciPy and bigfile. Each run
uses a new directory. Restart setup links the matching PART/PIG pair and
copies the power diagnostic so startup cannot overwrite its source.

Runtime subhalo finder
----------------------

With ``SubhaloFinderOn = 1`` (requires ``SnapshotWithFOF = 1`` and ``FOFSaveParticles = 1``) a subhalo finder runs after FOF at every PART/PIG output.
Membership is tracked from output to output as in HBT-HERONS (unbinding, sinking, orphans); properties follow Rockstar's recipes on the bound sets, with field spherical-overdensity masses for centrals.
The catalogue is written into the PIG: ``Subhalo/*`` (one row per resolved track) and ``Orphan/*`` blocks, the per-particle ``TrackId``, ``BindRank`` and ``BoundTrackId`` blocks, and Header attributes (``NumSubhalosTotal``, ``SubhaloStateComplete``, ``SubhaloWallTime``, ...). The PIG is also the finder's restart state.
``MP-Gadget <paramfile> 3 <n>`` reruns FOF and the finder for snapshot n from ``PART_n``.
Python tools: ``tools/subhalo_reader.py`` (reader), ``tools/subhalo_check.py`` (checks), ``tools/subhalo_compare_rockstar.py`` (comparison with Rockstar), ``tools/subhalo_compare_hbt.py`` (comparison with HBT-HERONS).
Parameters and defaults (meanings in ``gadget/params.c``):

===================================  =======  ========================  ========  ===============================  =======
Parameter                            Default  Parameter                 Default   Parameter                        Default
===================================  =======  ========================  ========  ===============================  =======
SubhaloFinderOn                      0        SubhaloMaxGatherFraction  0.5       SubhaloCollectiveMinPart         0
SubhaloMaxUnbindIterations           50       SubhaloRestartFresh       0         SubhaloTracerTypes               18
SubhaloPotentialTypes                51       SubhaloMinNumPart         20        SubhaloMinNumTracerPart          10
SubhaloNumTracerHostFinding          10       SubhaloLookupBatchBytes   67108864  SubhaloMajorProgenitorMassRatio  0.8
SubhaloBoundMassPrecision            0.995    SubhaloSourceRelaxFactor  3         SubhaloPotentialSampleSize       1000
SubhaloFinalPass                     0        SubhaloTreeOpenAngle      0.45      SubhaloMergeTrapped              1
SubhaloSinkSymmetric                 0        SubhaloCoreSize           20        SubhaloReassignGas               1
SubhaloNumNeighboursForReassignment  10       SubhaloUnbindWithThermal  0         SubhaloFieldSO                   1
SubhaloSOBins                        64       SubhaloSOSearchFactor     2         SubhaloSOMaxDoublings            3
SubhaloSORefineMinPart               1000     SubhaloMajorMergerRatio   0.3       SubhaloGeometricParents          0
SubhaloDebugForceExchangeFailure     0        SubhaloOrphanTracers      10
===================================  =======  ========================  ========  ===============================  =======

With SIDM and the finder both enabled, each accepted collision adds one to
both particles' transient ``TracerPenalty``. The finder uses
``exp(-TracerPenalty)`` to weight descendant votes and orphan centres; the
host vote of a resolved track uses rank weights alone. Completed
calls clear the counts; skipped calls keep them for the next call. The
penalty is a tracking heuristic and does not alter scattering or gravity.

The counts are saved: PART carries them as the block ``TracerPenalty`` when
any is nonzero, and PIG carries them for its particles. Restart from a
matching PART/PIG pair
whose PIG header has ``SubhaloStateComplete = 1`` and whose saved times agree.
Loading older finder state loses the intervening scattering counts;
``SubhaloRestartFresh = 0`` still allows that fallback, so verify the
loaded state in the startup log. ``SubhaloRestartFresh = 1``
allows new track identities when no complete state exists. Offline mode 3
reads the counts of the snapshot it is given. Of the checker's calls,
``tracking`` needs no penalties and ``orphans`` recomputes the orphan centres
with the saved ones.

The HCI ``stop`` file requests PART without requesting PIG. To preserve a
matched tracking checkpoint, request ``checkpoint``, wait for a complete
PART/PIG pair, then request ``terminate``. ``TimeLimitCPU`` also requests
both outputs when FOF is enabled. With ``CheckpointOutOfSequence = 1`` a
write requested this way is a checkpoint PART outside the output sequence
with no PIG; a restart from it loads the PIG of the previous listed output.
Such extra checkpoints increment the output file number, so identify a
restart by its saved time rather than assuming its OutputList index.

User Guide
----------

A longer user guide in LaTeX can be found here:
https://www.overleaf.com/read/kzksrgnzhtnh

IO Format
---------

The snapshot is in bigfile format. For data analysis in Python, use

.. code:: bash

   pip install bigfile

Refer to https://github.com/rainwoodman/bigfile for usage.

Otherwise directly open the blocks with Fortran or C, noting the data-type
information and attributes in header and attrs files (in plain text)

GLIBC 2.22
----------

Cray updated their GLIBC to 2.22+ recently.
A good move but it happens to be a buggy version of GLIBC:
https://sourceware.org/bugzilla/show_bug.cgi?id=19590
causing non-existing symbols like `_ZGVcN4v___log_finite`.
Adding `-lmvec -lmvec_nonshared` to GSL_LIBS works around the issue.

Bigfile
-------

Bigfile is incorporated using git-subtree, in the depends/bigfile prefix.
The command to update it (squash is currently mandatory) is:

.. code:: bash

    git subtree pull --prefix depends/bigfile "https://github.com/MP-Gadget/bigfile.git" master --squash

Contributors
------------

Gadget-2 was authored by Volker Springel.
The original P-GADGET3 was maintained by Volker Springel

MP-Gadget is maintained by Simeon Bird, Yu Feng and Yueying Ni.

Contributors to MP-Gadget include:

Yihao Zhou, Yanhui Yang. Nicholas Battaglia, Nianyi Chen, James Davies, Nishikanta Khandai, Karime Maamari, Chris Pederson, Phoebe Upton Sanderbeck, and Lauren Anderson.

Code review
-----------

Pull requests should ideally be reviewed. Here are some links on how to conduct review:

https://smartbear.com/learn/code-review/best-practices-for-peer-code-review/
http://web.mit.edu/6.005/www/fa15/classes/04-code-review/

Citation
--------

MP-Gadget was described most recently in https://arxiv.org/abs/2111.01160 and https://arxiv.org/abs/2110.14154 with various submodules having their own papers.

For usage of the code, here is a DOI for this repository that you can cite

.. image:: https://zenodo.org/badge/24486904.svg
   :target: https://zenodo.org/badge/latestdoi/24486904

Licence
-------

MP-Gadget is distributed under the terms of a 3-clause BSD license or the GNU General Public License v2 or later, at the option of the user. The use of PFFT and GSL libraries usually forces distribution under the terms of the GNU General Public License v3.

Status
------

master branch status:

.. image:: https://github.com/MP-Gadget/MP-Gadget/workflows/main/badge.svg
       :target: https://github.com/MP-Gadget/MP-Gadget/actions?query=workflow%3Amain
