Tutorial Coverage Map
=====================

Coverage Result
---------------

The released public denominator contains **248 operations** across
``PinchProblem``, ``PinchWorkspace``, targeting, all-period targeting,
components and returned component results, ordered case batches, HEN
design/result views, and plotting. The canonical manifest maps every operation
except those still under development to an executable tutorial code cell:
**244/248 operations are mapped**. Routine fake and guarded
real-engine pytest profiles provide
additional evidence for the specialist target-owned HPR map operation.

Operation coverage and notebook execution coverage are different. The ``base``
profile is executed in routine CI, as are ``interactive`` (in the unit lane) and
``slow-hpr`` (in the ``notebooks-hpr`` lane). Only ``solver`` is gated to
main-bound runs. A profile is not reported as executed merely because its
operations are mapped. The ``execution_evidence`` column distinguishes routine
execution, main-bound solver execution, and batch-delegation contracts.

The two Brayton callables, and their batch mirrors, are marked
``unmapped; under development``. They remain public but raise while the Brayton
solver is under development, so no tutorial demonstrates them.

Key Options
-----------

An operation counts as covered when any notebook calls it, whatever its
arguments, so the operation manifest cannot see an option no notebook uses.
``docs/_data/tutorial-option-coverage.csv``, written by the same generator,
lists the key options of mapped operations, each with the source text that
shows it and the notebook that demonstrates it. A demonstrated option's text
must appear in that notebook's code cells
(``test_a_demonstrated_option_is_in_its_notebooks_code``):
**7/9 key options are demonstrated**. The others
are the gaps the remaining tutorials close.

Configuration Options
---------------------

``docs/_data/configuration-option-coverage.csv``, written by the same
generator, lists every configuration option with the first notebook whose code
names it or, failing that, the first guide. Of the options, **13 are in a
notebook, 119 only in a guide, 70 only in the reference and 3 are internal**.
An internal option is set by the method that is called and refused from users.
The options only :doc:`../api/configuration-options` describes are named in
``REFERENCE_ONLY_OPTIONS``. The generator refuses an option that is neither
shown nor on that list, so a new one cannot be added unnoticed.

A notebook can also set an option through a named argument, such as
``load={"fraction": 0.25}``. That does not count here.

Results
-------

A mapped operation proves that a notebook calls a method, not that a result
came back. Each notebook therefore declares, in
``tests/support/notebook_results.py``, the results it must produce, and
``test_notebook_executes`` fails when one is missing, zero or empty in any
period.

Counting Rules
--------------

- The live public classes and accessors form the denominator.
- Only executable code-cell references count; Markdown mentions do not.
- Every manifest operation must exist live and every primary tutorial must be
  packaged.
- A removed operation leaves the denominator only after it is absent from the
  live facade and tutorials. No compatibility alias is counted.
- Properties and accessors use the ``cached observation`` semantic mode.
- Named analysis/design methods use ``explicit execution``. Export, dashboard
  and bundle-save calls use ``explicit side effect``. Plots, design-result
  views and read-only calls such as ``validate`` use ``cached observation``;
  calls that set up a case or component use ``preparation``.
- ``optional_dependency`` names the extras in ``pyproject.toml`` that an
  operation needs.
- Constructors and returned result operations are included; coverage is not
  limited to methods reached by a shallow accessor scan.
- Source type, zone scope, configuration precedence, placement, period scope,
  aggregation, workspace selection, HEN method, and plot behavior are tracked
  as separate semantic dimensions.

Execution Profiles
------------------

Every packaged notebook is executed by ``test_notebook_executes`` in
``tests/packaging/test_notebooks.py``. Each notebook carries the
``tutorial_profile`` marker plus the marker of the environment it needs:

- ``base`` and ``interactive``: no extra marker; run in the unit lane.
- ``slow-hpr``: ``tespy``; run in the ``notebooks-hpr`` lane.
- ``solver``: ``solver``; run in the solver job.

Run one profile locally with its declared extras installed, for example:

.. code-block:: bash

   uv run pytest tests/packaging/test_notebooks.py -m "tespy and tutorial_profile"

Use ``-m "solver and tutorial_profile"`` for the HEN notebooks, or
``-k test_notebook_executes`` for the whole series.

Release Verification Snapshot
-----------------------------

For this release candidate, all declared profiles were executed from clean
temporary directories:

- ``base``: 12 notebooks, passed in the routine non-solver suite;
- ``slow-hpr``: 4 notebooks, passed;
- ``solver``: 5 HEN notebooks, passed with the synthesis environment; and
- ``interactive``: 1 notebook, passed with dashboard launch guarded while real
  plot and workbook exports executed.

Numerical infeasibility is a valid screening result and is retained with its
reason. It is distinct from an unsupported method and from a test failure.

Canonical Manifest
------------------

.. csv-table:: Public operation to tutorial coverage
   :file: ../_data/tutorial-coverage.csv
   :header-rows: 1
   :class: longtable

.. csv-table:: Key options and the tutorials that demonstrate them
   :file: ../_data/tutorial-option-coverage.csv
   :header-rows: 1

.. csv-table:: Configuration options and where they are shown
   :file: ../_data/configuration-option-coverage.csv
   :header-rows: 1
   :class: longtable

API owners are documented in :doc:`../api/pinchproblem` and
:doc:`../api/pinchworkspace`. Tutorial owners are described in
:doc:`notebook-series`.
