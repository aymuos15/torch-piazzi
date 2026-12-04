"""The settings of piazzi's Lie group manifolds that PyPose's own updates implement."""

from __future__ import annotations

from .._manifolds import SE3 as _SE3
from .._manifolds import SO3 as _SO3

__all__ = ["SE3", "SO3"]


class SE3(_SE3):
    """:class:`piazzi.SE3` with PyPose's update: ``side="left"`` and ``retraction="exp"``.

    PyPose updates a pose as ``T <- Exp(delta) T``, on the left with the SE(3) exponential, and
    :func:`piazzi.pypose.least_squares` accepts only the settings of :class:`piazzi.SE3` that are
    this update. ``SE3(pivot=c)`` is ``piazzi.SE3(side="left", retraction="exp", pivot=c)``, a
    :class:`piazzi.SE3` like any other, which the native solvers accept too, so a problem can run
    on both with the same manifold.

    Args:
        pivot (Tensor or sequence of float, optional): a point ``c`` of shape ``(3,)``, in the world
            frame, that the rotation turns about, as in :class:`piazzi.SE3`. Default: ``None`` (the origin)

    Example::

        >>> import piazzi.pypose
        >>> M = piazzi.pypose.SE3(pivot=[1.0, 2.0, 3.0])
        >>> isinstance(M, piazzi.SE3), M.side, M.retraction
        (True, 'left', 'exp')
    """

    def __init__(self, pivot=None):
        super().__init__(side="left", retraction="exp", pivot=pivot)


class SO3(_SO3):
    """:class:`piazzi.SO3` with PyPose's update: ``side="left"``.

    PyPose updates a rotation as ``R <- Exp(delta) R``, and :func:`piazzi.pypose.least_squares`
    accepts only that setting of :class:`piazzi.SO3`. ``SO3()`` is ``piazzi.SO3(side="left")``,
    which the native solvers accept too.

    Example::

        >>> import piazzi.pypose
        >>> M = piazzi.pypose.SO3()
        >>> isinstance(M, piazzi.SO3), M.side
        (True, 'left')
    """

    def __init__(self):
        super().__init__(side="left")
