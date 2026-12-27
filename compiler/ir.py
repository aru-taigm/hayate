# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Expression DAG of one material: hash-consed, constant folded, emitted as HLSL with lazy branches."""
import re
import numpy as np

F = np.float32
HT = {'f': 'float', 'v': 'float3', 'q': 'float4', 'd': 'float2', 'b': 'bool', 'V': 'HyVoronoi'}
LAZY_MIN = 100.0   # do not branch for less work than this


def fnum(x):
    x = float(F(x))
    if x != x or x in (float('inf'), float('-inf')):
        return {'nan': 'asfloat(0x7fc00000u)', 'inf': 'asfloat(0x7f800000u)', '-inf': 'asfloat(0xff800000u)'}[repr(x)]
    s = '%.9g' % x
    return s + ('f' if ('.' in s or 'e' in s) else '.0f')


def lit(v):
    if isinstance(v, np.ndarray) and v.shape:
        return '%s(%s)' % ({2: 'float2', 3: 'float3', 4: 'float4'}[len(v)], ', '.join(fnum(x) for x in v))
    return fnum(v)


class E:
    """One value. fmt: HLSL with {0}.. for the arguments. py: numpy version for folding."""
    __slots__ = ('i', 't', 'fmt', 'args', 'py', 'cost', 'v', 'tags', 'reads', 'lazy', 'scope', 'zero', 'one')


class IR:
    def __init__(self):
        self.all, self.tab, self.subst = [], {}, {}

    def const(self, v):
        a = np.asarray(v, F)
        if a.shape:
            a = a.copy()
            t = {2: 'd', 3: 'v', 4: 'q'}[len(a)]
        else:
            a, t = F(a), 'f'
        k = ('const', t, np.asarray(a, F).tobytes())
        e = self.tab.get(k)
        if e is None:
            e = self._new(k, t, None, (), None, 0.0, frozenset(), frozenset())
            e.v = a
            z = np.all(np.asarray(a) == 0)
            o = np.all(np.asarray(a) == 1)
            e.zero, e.one = bool(z), bool(o)
        return e

    def _new(self, k, t, fmt, args, py, cost, tags, reads):
        e = E()
        e.i, e.t, e.fmt, e.args, e.py, e.cost, e.v = len(self.all), t, fmt, tuple(args), py, cost, None
        e.tags, e.lazy, e.scope, e.zero, e.one = tags, None, None, False, False
        r = set(reads)
        for a in args:
            r |= a.reads
        e.reads = frozenset(r)
        self.all.append(e)
        self.tab[k] = e
        return e

    def mk(self, t, fmt, *args, py=None, cost=1.0, tags=(), reads=(), zero=False, one=False):
        """zero/one: the value is exactly 0/1 for a noticeable part of the inputs."""
        if py is not None and args and all(a.v is not None for a in args):
            with np.errstate(all='ignore'):
                r = py(*[a.v for a in args])
            return self.const(np.asarray(r, F))
        k = (t, fmt, tuple(a.i for a in args))
        e = self.tab.get(k)
        if e is None:
            e = self._new(k, t, fmt, args, py, cost, frozenset(tags), reads)
            e.zero, e.one = zero, one
        return self.subst.get(e, e)

    def choose(self, cond, a, b):
        """Lazy select: only the chosen side is evaluated (when that side is worth a branch)."""
        if a is b:
            return a
        k = ('lazy', cond.i, a.i, b.i)
        e = self.tab.get(k)
        if e is None:
            e = self._new(k, a.t, '({0} ? {1} : {2})' if a.t in 'fb' else 'select({0}, {1}, {2})', (cond, a, b), None, 1.0, frozenset(), ())
            e.lazy = True
            e.zero, e.one = a.zero or b.zero, a.one or b.one
        return e


class Stmt:
    """text statement: fmt with {0}.. ; or a block: cond + body. Runs in order."""
    def __init__(self, fmt=None, args=(), cost=1.0, cond=None, body=None):
        self.fmt, self.args, self.cost, self.cond, self.body = fmt, tuple(args), cost, cond, body


class Scope:
    __slots__ = ('parent', 'depth', 'cond', 'neg')

    def __init__(self, parent, cond=None, neg=False):    # entered when cond is true (neg: false)
        self.parent, self.depth, self.cond, self.neg = parent, parent.depth + 1 if parent else 0, cond, neg


def lca(a, b):
    if a is None:
        return b
    while a is not b:
        if a.depth >= b.depth:
            a = a.parent
        else:
            b = b.parent
    return a


def reach(roots):
    seen, st = set(), list(roots)
    while st:
        e = st.pop()
        if e not in seen:
            seen.add(e)
            st.extend(e.args)
    return seen


def place(stmts):
    """Gives every value the innermost scope that covers all its uses. Returns the top scope and the scopes of the lazy arms."""
    top = Scope(None)
    uses, eager = [], set()

    def collect(sts, sc):
        for s in sts:
            uses.extend((a, sc) for a in s.args)
            if s.cond is not None:
                uses.append((s.cond, sc))
                s.sc = Scope(sc, s.cond)
                collect(s.body, s.sc)
    collect(stmts, top)
    live = sorted(reach(a for a, _ in uses), key=lambda e: -e.i)
    while True:
        for e in live:
            e.scope = None
        for a, sc in uses:
            a.scope = lca(a.scope, sc)
        arms = {}
        for e in live:
            if e.lazy and e not in eager:
                c, a, b = e.args
                sa, sb = Scope(e.scope, c), Scope(e.scope, c, True)
                arms[e] = (sa, sb)
                c.scope, a.scope, b.scope = lca(c.scope, e.scope), lca(a.scope, sa), lca(b.scope, sb)
            else:
                for a in e.args:
                    a.scope = lca(a.scope, e.scope)
        cost = {}
        for e in live:
            s = e.scope
            while s is not None:
                cost[s] = cost.get(s, 0.0) + (e.cost if e.v is None else 0.0)
                s = s.parent
        cheap = [e for e, (sa, sb) in arms.items() if max(cost.get(sa, 0), cost.get(sb, 0)) < LAZY_MIN]
        if not cheap:
            break
        eager.update(cheap)
    return top, arms


NOISE_CALL = re.compile(r'hy_noise_select<1u, (true|false), float3>\((.*), [{]1[}], [{]2[}], [{]3[}], [{]4[}], [{]5[}]\)$')


def batch_noise(ir, stmts, least=3):
    """Collects 3D fBM and distortion calls that can run at the same time and evaluates each such level in one loop (hy_noise_run):
    the same numbers from a fraction of the code; big materials spend most of their time fetching instructions otherwise.
    Returns (statements, table of the request constants) or None."""
    place(stmts)
    kids = lambda sts: [a for s in sts for a in list(s.args) + ([s.cond] + kids(s.body) if s.cond is not None else [])]
    todo = []
    for e in sorted(reach(kids(stmts)), key=lambda e: e.i):
        if e.v is not None or e.fmt is None: continue
        m = NOISE_CALL.match(e.fmt)
        if m and all(a.v is not None for a in e.args[1:4]) and 0 <= e.args[1].v <= 15: todo.append((e, m))
        elif e.fmt == 'hy_noise_distort({0}, {1})' and e.t == 'v': todo.append((e, None))
    if len(todo) < least: return None
    is_noise = {e for e, _ in todo}

    def path(e):
        r, s = [], e.scope
        while s.parent is not None: r.append((s.cond, s.neg)); s = s.parent
        return r[::-1]
    paths = {e: path(e) for e in is_noise}
    memo_l, busy = {}, set()

    def level(e):                                            # noise calls that have to be finished before e can be computed
        if e in memo_l: return memo_l[e]
        r = max([level(a) for a in e.args], default=0)
        if e in is_noise: r = max([r] + [level(c) for c, _ in paths[e]]) + 1
        memo_l[e] = r
        return r
    memo, consts = {}, []

    def rebuild(e):
        if e.v is not None: return e
        r = memo.get(e)
        if r is None:
            if e in is_noise: raise AssertionError('noise used before its level')
            a = [rebuild(x) for x in e.args]
            r = e if all(x is y for x, y in zip(a, e.args)) else ir.choose(*a) if e.lazy else ir.mk(e.t, e.fmt, *a, py=e.py, cost=e.cost, tags=e.tags, reads=e.reads, zero=e.zero, one=e.one)
            memo[e] = r
        return r

    def request(detail, rough, lac, norm):
        d = float(detail); n = int(d); frac = d - n
        consts.append('float4(%d.0f, %s, %s, %s)' % ((n + 1 if frac else n) + (64 if norm else 0), fnum(rough), fnum(lac), fnum(frac)))
        return len(consts) - 1
    out, levels = [], {}
    for e, m in todo: levels.setdefault(level(e), []).append((e, m))
    size = 0
    for lv in sorted(levels):
        root, res, count = ([], {}), [], 0                   # tree of the conditions around the calls
        for e, m in levels[lv]:
            node = root
            for c, neg in paths[e]:
                c = rebuild(c)
                node = node[1].setdefault((c, neg), ([], {}))
            p = rebuild(e.args[0])
            if m:
                k = request(e.args[1].v, e.args[2].v, e.args[3].v, m.group(1) == 'true'); count += 1
                node[0].append(Stmt('hy_noise_add(%du, %s);' % (k, m.group(2)), (p,)))
                res.append((e, ir.mk('f', 'hy_nr[%d]' % k, cost=1.0, tags=e.tags, reads=e.reads)))
            else:
                k = [request(0, 1, 1, False) for _ in range(3)]; count += 3
                for i in range(3): node[0].append(Stmt('hy_noise_add(%du, {0} + hy_noise_ofs[%d].xyz);' % (k[i], i), (p,)))
                r = ir.mk('v', 'float3(hy_nr[%d], hy_nr[%d], hy_nr[%d])' % tuple(k), cost=1.0, reads=e.reads)
                res.append((e, ir.mk('v', '({0} + {1} * {2})', p, r, rebuild(e.args[1]), cost=3.0, tags=e.tags, reads=e.reads)))
        size = max(size, count)

        def block(node):
            return list(node[0]) + [Stmt(cond=ir.mk('b', '!({0})', c, cost=1.0) if neg else c, body=block(x)) for (c, neg), x in node[1].items()]
        out += block(root) + [Stmt('hy_noise_run();')]
        for e, r in res: memo[e] = r

    def again(sts):
        return [Stmt(cond=rebuild(s.cond), body=again(s.body), cost=s.cost) if s.cond is not None else Stmt(s.fmt, [rebuild(a) for a in s.args], s.cost) for s in sts]
    return out + again(stmts), consts, size


def emit(ir, stmts, indent='  '):
    """HLSL of a statement list."""
    top, arms = place(stmts)
    out, name, uid = [], {}, [0]

    def ref(e):
        return lit(e.v) if e.v is not None else name[e]

    def deps(roots, sc, ind):
        for e in sorted(reach(roots), key=lambda e: e.i):
            if e.v is None and e.scope is sc and e not in name:
                n = '%s%d' % (e.t, e.i)
                if e in arms:
                    sa, sb = arms[e]
                    c, a, b = e.args
                    out.append('%s%s %s;' % (ind, HT[e.t], n))
                    out.append('%s[branch] if (%s) {' % (ind, ref(c)))
                    deps([a], sa, ind + '  ')
                    out.append('%s  %s = %s;' % (ind, n, ref(a)))
                    out.append('%s}' % ind)
                    out.append('%selse {' % ind)
                    deps([b], sb, ind + '  ')
                    out.append('%s  %s = %s;' % (ind, n, ref(b)))
                    out.append('%s}' % ind)
                else:
                    out.append('%sconst %s %s = %s;' % (ind, HT[e.t], n, e.fmt.format(*[ref(a) for a in e.args])))
                name[e] = n

    def needs(sts):
        for s in sts:
            yield from s.args
            if s.cond is not None:
                yield s.cond
                yield from needs(s.body)

    def run(sts, sc, ind):
        for s in sts:
            deps(list(needs([s])), sc, ind)
            if s.cond is not None:
                out.append('%s[branch] if (%s) {' % (ind, ref(s.cond)))
                run(s.body, s.sc, ind + '  ')
                out.append('%s}' % ind)
            else:
                uid[0] += 1
                for ln in s.fmt.replace('$U', str(uid[0])).format(*[ref(a) for a in s.args]).split('\n'):
                    out.append(ind + ln)
    run(stmts, top, indent)
    return '\n'.join(out) + ('\n' if out else '')
