"""Scalar autodiff engine (Lab 5, parts 1-3). To be implemented by you."""
from __future__ import annotations


class Value:
    """A scalar node in a computation graph.

    Attributes:
        data:      float value of this node
        grad:      accumulated d(output)/d(self), starts at 0.0
        _parents:  tuple of input Value nodes
        _backward: callable that pushes self.grad into the parents
    """

    def __init__(self, data: float, _parents: tuple = ()):
        # TODO (part 1): store data, grad, parents, local backward rule
        raise NotImplementedError

    def __add__(self, other):
        # TODO (part 2): build the output node and record the edge
        raise NotImplementedError

    def __mul__(self, other):
        raise NotImplementedError

    def __pow__(self, exponent):
        raise NotImplementedError

    def relu(self):
        raise NotImplementedError

    # If you mix floats and Values (e.g. 2 * x or x + 1), you will need
    # __radd__ and __rmul__ too.

    def backward(self):
        # TODO (part 3):
        #   1. topologically sort the graph reachable from self
        #   2. self.grad = 1.0
        #   3. walk the sorted list in reverse, calling each local rule
        #   4. accumulate with +=, never overwrite
        raise NotImplementedError
