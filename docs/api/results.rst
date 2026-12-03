Results and callbacks
=====================

.. currentmodule:: piazzi

Every solver and wrapper returns an :class:`OptimizeResult`, and passes an
:class:`IterationInfo` to ``callback`` after every iteration. :func:`print_progress` is a
ready-made callback that prints them.

.. autoclass:: OptimizeResult
   :members: evaluation_cost

.. autoclass:: IterationInfo
   :members: evaluation_cost

.. autofunction:: print_progress
