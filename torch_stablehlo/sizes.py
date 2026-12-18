"""Sizes and scalars: static sizes, dynamic dimensions, and Python and symbolic scalars.

A symbolic value is computed from its SymPy expression as a 0-dim value: i64 for an integer, f64
for a float, and i1 for a bool.
"""

from dataclasses import dataclass, field

import torch
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import stablehlo as shlo

from .compare import compare_values
from .dtypes import I64

# MLIR's marker of a dynamic dimension, `?`, in a shape
DYNAMIC = ir.ShapedType.get_dynamic_size()
F64 = torch.float64
# Python scalars, and the symbolic scalars that a graph contains
SCALARS = (bool, int, float, torch.SymBool, torch.SymInt, torch.SymFloat)
SYMBOLIC = (torch.SymBool, torch.SymInt, torch.SymFloat)
# SymPy n-ary functions, each a left fold of one binary StableHLO op
FOLDS = {
    'Add': shlo.AddOp,
    'Mul': shlo.MulOp,
    'Max': shlo.MaxOp,
    'Min': shlo.MinOp,
    'And': shlo.AndOp,
    'Or': shlo.OrOp,
    'BitwiseFn_bitwise_and': shlo.AndOp,
    'BitwiseFn_bitwise_or': shlo.OrOp,
}
# SymPy relations and their comparison directions
COMPARES = {
    'Equality': 'EQ',
    'Unequality': 'NE',
    'StrictLessThan': 'LT',
    'LessThan': 'LE',
    'StrictGreaterThan': 'GT',
    'GreaterThan': 'GE',
}
# SymPy roundings to an integer and their f64 ops
ROUNDS = {
    'FloorToInt': shlo.FloorOp,
    'CeilToInt': shlo.CeilOp,
    'RoundToInt': shlo.RoundNearestEvenOp,
}


@dataclass(frozen=True)
class DynamicDim:
    """A dynamic dimension, `?` in types: its SymPy `expr`, or None and `at`, the (value, dim)
    that it is read from."""

    expr: object
    at: tuple = field(default=None, compare=False)


@dataclass(frozen=True)
class SymbolSource:
    """A symbol solved from a size `scale * symbol + rest` found `at` a (value, dim) or i64 scalar."""

    at: object
    scale: object
    rest: object


def size(d):
    """Size `d` as an int, or a `DynamicDim` for a symbolic one."""
    if not isinstance(d, torch.SymInt) or d.node.expr.is_number:
        return int(d)
    return DynamicDim(d.node.expr)


def scalar_dtype(val):
    """The dtype of Python or symbolic scalar `val` in the graph: bool, i64, or f64."""
    if isinstance(val, (bool, torch.SymBool)):
        return torch.bool
    return I64 if isinstance(val, (int, torch.SymInt)) else F64


def shape_of(x):
    """The sizes of MLIR value `x`, each `?` as a `DynamicDim` read from `x`."""
    shape = ir.RankedTensorType(x.type).shape
    return [s if s != DYNAMIC else DynamicDim(None, (x, d)) for d, s in enumerate(shape)]


def static(sizes):
    return all(isinstance(s, int) for s in sizes)


def same(xs, sizes):
    """Whether `xs` and `sizes` agree: equal ints, or `?` against `?`."""
    return len(xs) == len(sizes) and all(
        a == b if isinstance(a, int) else isinstance(b, DynamicDim) for a, b in zip(xs, sizes)
    )


class Sizes:
    """The `Builder` mixin for sizes and scalars as 0-dim values, using its `const`, `convert`,
    `reshape`, and `syms`."""

    def num(self, a):
        """Size argument `a`, an int or a SymInt node, as an int or a `DynamicDim`."""
        return size(a.meta['val']) if isinstance(a, torch.fx.Node) else a

    def sized(self, s):
        """Size `s`, an int, a `DynamicDim`, or an i64 scalar, as an i64 scalar."""
        if isinstance(s, ir.Value):
            return s
        if isinstance(s, int):
            return self.const(s, I64)
        if s.expr is None:
            if s.at is None:
                raise NotImplementedError(
                    f'A dynamic dimension of {self.node.name} is not supported without a symbolic '
                    'expression or a value to read it from.'
                )
            # A dynamic dimension from a type: `get_dimension_size` of its value
            return self.dim(*s.at)
        return self.expr(s.expr)

    def scalar(self, val):
        """Python or symbolic scalar `val` as a 0-dim value in its `scalar_dtype`."""
        dtype = scalar_dtype(val)
        if isinstance(val, SYMBOLIC):
            return self.convert(self.expr(val.node.expr), dtype)
        return self.const(val, dtype)

    def bind(self, e, at):
        """Record in `syms` how to read the one unbound symbol of integer size `e` from `at`.

        `at` is a (value, dim) whose size is `e`, or an i64 scalar equal to `e`. Nothing is recorded
        unless `e` is linear in that symbol.
        """
        if e.is_Symbol:
            if e not in self.syms or isinstance(self.syms[e], SymbolSource):
                self.syms[e] = at
            return
        loose = e.free_symbols - self.syms.keys()
        if len(loose) != 1:
            return
        (sym,) = loose
        e = e.expand()
        scale = e.coeff(sym)
        rest = e - scale * sym
        if scale.is_Integer and scale != 0 and sym not in rest.free_symbols:
            self.syms[sym] = SymbolSource(at, scale, rest)

    def read(self, at):
        """The i64 scalar of a `syms` entry: a (value, dim) size, a solved `SymbolSource`, or itself."""
        if isinstance(at, tuple):
            return self.dim(*at)
        if not isinstance(at, SymbolSource):
            return at
        n = self.read(at.at)
        if at.rest != 0:
            n = shlo.SubtractOp(n, self.expr(at.rest)).result
        return shlo.DivOp(n, self.expr(at.scale)).result

    def expr(self, e):
        """SymPy expression `e` as a 0-dim value, its symbols read from `syms`: i64 for an integer,
        f64 for a float, and i1 for a bool."""
        if e.is_number:
            return self.const(int(e), I64) if e.is_Integer else self.const(float(e), F64)
        if e.is_Symbol:
            if e not in self.syms:
                raise NotImplementedError(
                    f'Unbound size symbol {e} is not supported: no input or node has a size to '
                    'read it from.'
                )
            self.syms[e] = self.read(self.syms[e])
            return self.syms[e]
        kind = type(e).__name__
        if kind in ('FloorToInt', 'CeilToInt') and type(e.args[0]).__name__ == 'IntTrueDiv':
            # A rounded integer quotient, computed exactly by `floordiv`
            a, b = [self.expr(x) for x in e.args[0].args]
            if kind == 'FloorToInt':
                return self.floordiv(a, b)
            # Ceiling as the negated floor of the negation
            return shlo.NegOp(self.floordiv(shlo.NegOp(a).result, b)).result
        if kind in ('Pow', 'PowByNatural') and e.args[1].is_Integer and e.args[1] > 0:
            # A constant positive power, as repeated products
            v = base = self.expr(e.args[0])
            for _ in range(int(e.args[1]) - 1):
                v = shlo.MulOp(v, base).result
            return v
        if kind == 'Piecewise':
            # Each condition in turn, the last one always true
            values = [self.expr(v) for v, _ in e.args]
            values, _ = self.promoted(values)
            out = values[-1]
            for v, (_, cond) in reversed(list(zip(values[:-1], e.args[:-1]))):
                out = shlo.SelectOp(self.expr(cond), v, out).result
            return out
        args, dtype = self.promoted([self.expr(a) for a in e.args])
        if kind in FOLDS:
            v = args[0]
            for a in args[1:]:
                v = FOLDS[kind](v, a).result
            return v
        if kind in COMPARES:
            return compare_values(*args, COMPARES[kind], dtype)
        if kind == 'Not':
            return shlo.NotOp(args[0]).result
        if kind == 'FloorDiv':
            q = self.floordiv(*args)
            power = e.args[1]
            if type(power).__name__ == 'PowByNatural' and power.args[0] == 2:
                # `a >> s` for `s` above 62 is 0 or -1, as in Python.
                big = compare_values(self.expr(power.args[1]), self.const(62, I64), 'GT', I64)
                sign = shlo.ShiftRightArithmeticOp(args[0], self.const(63, I64)).result
                q = shlo.SelectOp(big, sign, q).result
            return q
        if kind == 'Mod':
            # `Mod` has nonnegative operands, so the truncated remainder is exact.
            return shlo.RemOp(*args).result
        if kind == 'PowByNatural':
            # A dynamic natural power: an integer `pow` whose exponent is never negative
            return shlo.PowOp(*args).result
        if kind == 'PythonMod':
            # Python's `%`: the remainder of the floored quotient
            a, b = args
            return shlo.SubtractOp(a, shlo.MulOp(self.floordiv(a, b), b).result).result
        # The remaining kinds are float math in f64.
        args = [self.convert(a, F64) for a in args]
        if kind == 'ToFloat':
            return args[0]
        if kind in ('IntTrueDiv', 'FloatTrueDiv'):
            return shlo.DivOp(*args).result
        if kind == 'FloatPow':
            return shlo.PowOp(*args).result
        if kind == 'OpaqueUnaryFn_sqrt':
            return shlo.SqrtOp(args[0]).result
        if kind in ROUNDS:
            return self.convert(ROUNDS[kind](args[0]).result, I64)
        if kind == 'TruncToInt':
            return self.convert(args[0], I64)
        raise NotImplementedError(f'Size expression {e} is not supported: it uses {kind}.')

    def promoted(self, vs):
        """0-dim values `vs` in one dtype, and that dtype: f64 if any is a float, else i64 if
        any is an integer, else bool."""
        types = {ir.RankedTensorType(v.type).element_type for v in vs}
        if ir.F64Type.get() in types:
            dtype = F64
        else:
            dtype = torch.bool if types == {ir.IntegerType.get_signless(1)} else I64
        return [self.convert(v, dtype) for v in vs], dtype

    def floordiv(self, a, b):
        """The floor of `a / b` for i64 scalars: the truncated quotient, less 1 when the remainder
        and `b` differ in sign."""
        q, r = shlo.DivOp(a, b).result, shlo.RemOp(a, b).result
        zero = self.const(0, I64)
        flip = compare_values(r, zero, 'NE', I64)
        # The signs differ where the i1 values compare unequal.
        r_neg = compare_values(r, zero, 'LT', I64)
        b_neg = compare_values(b, zero, 'LT', I64)
        signs = compare_values(r_neg, b_neg, 'NE', torch.bool)
        less = shlo.AndOp(flip, signs).result
        return shlo.SubtractOp(q, self.convert(less, I64)).result

    def dim(self, x, d):
        """The size of dimension `d` of `x` as an i64 scalar, by `get_dimension_size` if dynamic."""
        s = shape_of(x)[d]
        if isinstance(s, int):
            return self.const(s, I64)
        return self.convert(shlo.GetDimensionSizeOp(x, d).result, I64)

    def extent(self, sizes):
        """`sizes` as a 1-D i64 shape operand, one element per dimension."""
        parts = [self.reshape(self.sized(s), [1]) for s in sizes]
        return parts[0] if len(parts) == 1 else shlo.ConcatenateOp(parts, 0).result
