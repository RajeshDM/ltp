"""The relaxed plan of ploi/relaxed_plan.py, computed faster (C1).

Opt-in (GABAR_FAST_RELAXED=1). Same results as pyperplan, which is not only
about the values: many relaxed plans have equal cost, pyperplan keeps the one
its iteration order meets first, and the --relaxed-plan models were trained on
that one. So everything that decides a tie is kept - the order of the ground
operators, of each operator's add effects and of the state's facts, all built
with the same set operations - and only the work around it changes:

  grounding   pyperplan matches a regular expression against every initial fact
              for every (object, parameter), then tries every combination of
              the surviving objects. Here static preconditions are looked up in
              an index and checked as soon as their parameters are bound; the
              combinations that survive come out in the same order.
  per state   facts and operators are integers; operators' unsatisfied-
              precondition counts carry over from the previous state; with unit
              costs the priority queue is one first-in-first-out list per
              distance; the search stops where pyperplan's does.

tools/golden_rollouts.py and tests/test_fast_rollout.py compare the two.
"""

import gc
import itertools
import re

INF = float("inf")


# ── grounding ───────────────────────────────────────────────────────────────

def ground(problem):
    """pyperplan.grounding.ground(problem, remove_statics_from_initial_state=
    False), without its two exhaustive loops."""
    from pyperplan import grounding as pg
    from pyperplan.task import Task
    domain = problem.domain
    actions = domain.actions.values()
    objects = problem.objects
    objects.update(domain.constants)
    statics = set(pg._get_statics(domain.predicates.values(), actions))
    type_map = pg._create_type_map(objects)
    init = pg._get_partial_state(problem.initial_state)
    if not all(re.fullmatch(r"[\w-]+", o) for o in objects):
        # pyperplan's regular expressions misread such names; keep its result.
        return pg.ground(problem, remove_statics_from_initial_state=False,
                         remove_irrelevant_operators=True)
    static_facts = {}
    for atom in problem.initial_state:
        if atom.name in statics:
            static_facts.setdefault(atom.name, set()).add(tuple(n for n, _ in atom.signature))
    operators = []
    for action in actions:
        operators.extend(_ground_action(action, type_map, statics, static_facts, init, pg))
    goals = pg._get_partial_state(problem.goal)
    facts = pg._collect_facts(operators) | goals
    return Task(problem.name, facts, init, goals, _relevant(operators, goals))


def _ground_action(action, type_map, statics, static_facts, init, pg):
    names = [name for name, _ in action.signature]
    slot = {name: i for i, name in enumerate(names)}
    # The candidates of each parameter in pyperplan's order: it builds this
    # very set and then only removes elements, which moves none of the others.
    candidates = {}
    for name, param_types in action.signature:
        candidates[name] = set(itertools.chain(*[type_map[t] for t in param_types]))
    order = [list(candidates[n]) for n in names]
    if len(slot) != len(names):     # a repeated parameter name: not ours to interpret
        return pg._ground_action(action, type_map, list(statics), init)

    # Static preconditions, each checked at the slot that completes it.
    checks = [[] for _ in names]
    for atom in action.precondition:
        if atom.name not in statics:
            continue
        args = [slot.get(n, n) for n, _ in atom.signature]      # slot, or a constant's name
        rows = static_facts.get(atom.name, set())
        rows = {r for r in rows if len(r) == len(args)
                and all(type(a) is int or a == v for a, v in zip(args, r))}
        slots = [a for a in args if type(a) is int]
        if not slots:
            if not rows:
                return []
            continue
        checks[max(slots)].append((args, rows))
    # For the last-bound slot of a check: values of the earlier ones -> allowed.
    tables = []
    for i, here in enumerate(checks):
        tables.append([])
        for args, rows in here:
            earlier = [k for k, a in enumerate(args) if type(a) is int and a != i]
            own = [k for k, a in enumerate(args) if a == i and type(a) is int]
            table = {}
            for r in rows:
                if all(r[k] == r[own[0]] for k in own):
                    table.setdefault(tuple(r[k] for k in earlier), set()).add(r[own[0]])
            tables[i].append(([args[k] for k in earlier], table))
    for i in range(len(names)):
        for earlier, table in tables[i]:
            if not earlier:
                allowed = table.get((), ())
                order[i] = [o for o in order[i] if o in allowed]
    if not all(order):
        return []
    rank = [{o: k for k, o in enumerate(objs)} for objs in order]
    out, chosen = [], [None] * len(names)

    def extend(i):
        if i == len(names):
            op = pg._create_operator(action, dict(zip(names, chosen)), statics, init)
            if op:
                out.append(op)
            return
        allowed = None
        for earlier, table in tables[i]:
            if earlier:
                found = table.get(tuple(chosen[j] for j in earlier))
                if not found:
                    return
                allowed = found if allowed is None else allowed & found
        values = order[i]
        if allowed is not None:
            r = rank[i]
            if len(allowed) * 4 < len(values):
                values = sorted((o for o in allowed if o in r), key=r.__getitem__)
            else:
                values = [o for o in values if o in allowed]
        for o in values:
            chosen[i] = o
            extend(i + 1)

    extend(0)
    return out


def _relevant(operators, goals):
    """pyperplan's relevance analysis: drop effects (and operators) that cannot
    contribute to the goal. Its fixpoint sweeps all operators until nothing
    changes; here an operator is looked at when one of its effects turns
    relevant."""
    by_effect = {}
    for i, op in enumerate(operators):
        for f in op.add_effects | op.del_effects:
            by_effect.setdefault(f, []).append(i)
    relevant, seen = set(goals), bytearray(len(operators))
    todo = list(goals)
    while todo:
        for i in by_effect.get(todo.pop(), ()):
            if not seen[i]:
                seen[i] = 1
                for f in operators[i].preconditions:
                    if f not in relevant:
                        relevant.add(f)
                        todo.append(f)
    if any(len(op.add_effects) >= len(relevant) for op in operators):
        from pyperplan import grounding as pg       # `&` would iterate the other set
        return pg._relevance_analysis(operators, goals)
    kept = []
    for op in operators:
        op.add_effects = op.add_effects & relevant
        op.del_effects = op.del_effects & relevant
        if op.add_effects or op.del_effects:
            kept.append(op)
    return kept


def load(problem):
    """RelaxedTask of a parsed pyperplan problem. Hundreds of thousands of
    operators are allocated and none freed, so the garbage collector, which
    would rescan them again and again, waits until they are built."""
    collecting = gc.isenabled()
    gc.disable()
    try:
        return RelaxedTask(ground(problem))
    finally:
        if collecting:
            gc.enable()


# ── per state ───────────────────────────────────────────────────────────────

class RelaxedTask:
    """One grounded task; info() is relaxed_plan.relaxed_info for its states."""

    def __init__(self, task):
        self._facts = task.facts
        self._goals = task.goals
        self._id = {f: i for i, f in enumerate(task.facts)}
        ops = task.operators
        self._names = [op.name for op in ops]
        self._parsed = {}                                # operator -> its key, on demand
        self._pre = [tuple(self._id[f] for f in op.preconditions) for op in ops]
        # In the add effects' own iteration order, which breaks ties.
        self._adds = [tuple(self._id[f] for f in op.add_effects) for op in ops]
        self._users = [[] for _ in self._id]
        self._adders = [[] for _ in self._id]
        for i, pre in enumerate(self._pre):
            for f in pre:
                self._users[f].append(i)
            for f in self._adds[i]:
                self._adders[f].append(i)
        self._goal_ids = [self._id[g] for g in task.goals]
        self._goal_keys = [_parse(g) for g in task.goals]
        self._text = {}                                  # Literal -> fact string
        self._literals, self._all = frozenset(), set()   # last state, and its strings
        self._true = frozenset()                         # state the counts are for
        self._missing = [len(p) for p in self._pre]      # unsatisfied preconditions
        self._ready = {i for i, m in enumerate(self._missing) if not m}

    def _name(self, i):
        key = self._parsed.get(i)
        if key is None:
            key = self._parsed[i] = _parse(self._names[i])
        return key

    def _sync(self, state):
        """Update the unsatisfied-precondition counts to `state` (fact strings)."""
        missing, ready = self._missing, self._ready
        for f in self._true - state:
            for i in self._users[self._id[f]]:
                if not missing[i]:
                    ready.discard(i)
                missing[i] += 1
        for f in state - self._true:
            for i in self._users[self._id[f]]:
                missing[i] -= 1
                if not missing[i]:
                    ready.add(i)
        self._true = state

    def info(self, literals, key):
        """(helpful action keys, {open goal key: hAdd distance}, hFF, enabling
        action keys) for the state `literals`; `key` is relaxed_plan._key."""
        text = self._text

        def strings(lits):
            for l in lits:
                t = text.get(l)
                if t is None:
                    t = text[l] = "(" + " ".join(key(l.predicate.name, l.variables)) + ")"
                yield t
        # The same set operations as relaxed_info and calc_h_with_plan: their
        # iteration order is the order in which pyperplan expands the state.
        # `&` walks the smaller set (the right one of equals), so with fewer
        # facts than literals - many static ones - the left side's own order is
        # irrelevant and it can be kept from the previous state.
        if len(self._facts) <= len(literals):
            gone, come = self._literals - literals, literals - self._literals
            self._all.difference_update(strings(gone))
            self._all.update(strings(come))
            self._literals = literals
            state = self._all & self._facts
        else:
            state = frozenset(strings(literals)) & self._facts
        order = [self._id[f] for f in set(state)]
        self._sync(state)

        dist, achiever = self._search(order)
        open_goals = [(g, k) for g, k in zip(self._goal_ids, self._goal_keys) if dist[g] != 0]
        distance = {k: dist[g] for g, k in open_goals}
        helpful, value = set(), INF
        if all(dist[g] < INF for g in self._goal_ids):
            plan, seen, todo = set(), set(self._goal_ids), list(self._goal_ids)
            while todo:
                i = achiever[todo.pop()]
                if i >= 0:
                    plan.add(self._name(i))
                    if not self._missing[i]:
                        helpful.add(self._name(i))
                    for f in self._pre[i]:
                        if f not in seen:
                            seen.add(f)
                            todo.append(f)
            value = len(plan)

        # Facts that are the only missing precondition of an open goal's achiever.
        wanted, missing = set(), self._missing
        for g, _ in open_goals:
            for i in self._adders[g]:
                if missing[i] == 1:
                    for f in self._pre[i]:
                        if dist[f] != 0:
                            wanted.add(f)
        enables = {self._name(i) for f in wanted for i in self._adders[f] if not missing[i]}
        return helpful, distance, value, enables

    def _search(self, order):
        """pyperplan's Dijkstra pass: (distance, cheapest achiever) per fact."""
        dist, achiever = [INF] * len(self._users), [-1] * len(self._users)
        for f in order:
            dist[f] = 0
        goals = set(self._goal_ids)
        left = len(goals)
        if not left:
            return dist, achiever
        users, adds, pre = self._users, self._adds, self._pre
        queues = {}
        expanded = bytearray(len(dist))

        # Distance 0: every fact of the state in order. Only operators all of
        # whose preconditions hold can fire, each when its last one is reached.
        cut = None
        at = {f: k for k, f in enumerate(order)}
        for k, f in enumerate(order):
            if f in goals:
                left -= 1
                if not left:
                    cut = k         # pyperplan stops after expanding this fact
                    break
        # An operator without preconditions never fires: calc_h_with_plan does
        # not queue pyperplan's start state.
        fired = sorted((max(at[f] for f in pre[i]), i) for i in self._ready if pre[i])
        first = queues[1] = []
        for k, i in fired:
            if cut is not None and k > cut:
                break
            for f in adds[i]:
                if dist[f] > 1:
                    dist[f] = 1
                    achiever[f] = i
                    first.append(f)
        if cut is not None:
            return dist, achiever

        count = self._missing[:]
        d = 1
        while queues:
            queue = queues.get(d)
            if queue is None:
                d = min(queues)
                continue
            for f in queue:         # grows never: every operator costs at least 1
                if expanded[f] or dist[f] == 0:
                    continue
                if f in goals:
                    left -= 1
                for i in users[f]:
                    count[i] -= 1
                    if not count[i]:
                        cost = 1
                        for p in pre[i]:
                            cost += dist[p]
                        for n in adds[i]:
                            if cost < dist[n]:
                                dist[n] = cost
                                achiever[n] = i
                                later = queues.get(cost)
                                if later is None:
                                    later = queues[cost] = []
                                later.append(n)
                expanded[f] = 1
                if not left:
                    return dist, achiever
            del queues[d]
            d += 1
        return dist, achiever


def _parse(s):
    return tuple(p.lower() for p in s.strip("()").split())
