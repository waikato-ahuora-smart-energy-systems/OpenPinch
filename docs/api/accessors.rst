Accessors
=========

A :class:`~OpenPinch.PinchProblem` reaches its analyses through accessors:
``problem.target`` targets, ``problem.target.all_periods`` runs a target once
per operating period, ``problem.design`` designs heat exchanger networks and
returns a design view, ``problem.plot`` draws the solved results, and
``problem.components`` adds process components. A
:class:`~OpenPinch.PinchWorkspace` batch (``workspace.cases(...)``) mirrors the
target and design accessors over several cases.

The accessor classes live in private modules: reach them through a problem
or a workspace, not by import. Their names are stable; their modules are not.

Targeting
---------

.. autoclass:: OpenPinch.application._problem.accessors.target.TargetAccessor
   :members:

.. autoclass:: OpenPinch.application._problem.accessors.target.AllPeriodsTargetAccessor
   :members:

Network design
--------------

.. autoclass:: OpenPinch.application._problem.accessors.design.DesignAccessor
   :members:
   :inherited-members:

.. autoclass:: OpenPinch.application._problem.output.design_view.HeatExchangerNetworkDesignView
   :members:

Plots
-----

.. autoclass:: OpenPinch.presentation.graphs.problem.PlotAccessor
   :members:

Components
----------

.. autoclass:: OpenPinch.application._problem.accessors.component.ComponentAccessor
   :members:

Workspace batches
-----------------

.. autoclass:: OpenPinch.application.workspace.CaseBatch
   :members:

.. autoclass:: OpenPinch.application.workspace.CaseBatchResult
   :members:
