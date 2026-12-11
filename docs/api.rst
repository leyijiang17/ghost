API reference
=============

Every name is available as ``ghost.<name>``.

Driver
------

``ghost.GHOST`` is an alias of ``ghost.ghost``.

.. autofunction:: ghost.ghost

.. autoclass:: ghost.GhostResult

Cost
----

.. autofunction:: ghost.validate_inputs

.. autofunction:: ghost.prepare_masses

.. autofunction:: ghost.weighted_pca

.. autoclass:: ghost.PCAResult

.. autofunction:: ghost.build_regulation_matrix

.. autofunction:: ghost.resolve_regulatory_centre

.. autofunction:: ghost.regulatory_whitening

.. autofunction:: ghost.regulatory_compatibility

.. autofunction:: ghost.squared_pc_distances

.. autofunction:: ghost.match_compatibility_scale

.. autoclass:: ghost.ScalingResult

.. autofunction:: ghost.form_effective_cost

Sinkhorn
--------

.. autofunction:: ghost.solve_entropic_ot

.. autoclass:: ghost.SinkhornResult

Nirvana
-------

.. autofunction:: ghost.solve_open_ot

.. autoclass:: ghost.OpenResult

Dynamics
--------

.. autofunction:: ghost.transition_dynamics

.. autofunction:: ghost.reconstruct_operator

.. autofunction:: ghost.check_signs

.. autofunction:: ghost.angular_diagnostic

.. autoclass:: ghost.DynamicsResult

.. autoclass:: ghost.OperatorResult

.. autoclass:: ghost.SignCheck

.. autoclass:: ghost.AngularResult

Hodge
-----

.. autofunction:: ghost.complete_graph_hodge

.. autofunction:: ghost.reachability_graph

.. autoclass:: ghost.HodgeResult

.. autoclass:: ghost.ReachabilityResult
