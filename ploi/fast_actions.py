"""Applicable actions and successor states without grounding the task (C1, C2).

pddlgym's LiteralActionSpace grounds the WHOLE task once per problem with Fast
Downward's instantiator and then filters that list for every state. On large
problems the one-off grounding alone takes a minute or never ends (IPC 2023
Ferry hard: 65 s; Childsnack hard: 47 million actions in the first state), and
the filter is linear in all reachable actions, not in the applicable ones.

ActionEngine computes the same set by joining each schema's preconditions over
an index of the state's facts, and keeps it up to date from one state to the
next: an action changes a handful of facts, and only groundings that use one of
them can change status. Any two states may follow each other (a revert after a
revisited state is just another small difference).

Same semantics as pddlgym, on purpose:
  - groundings that repeat an object are not actions (pddlgym drops them);
  - typed parameters accept objects of the type or of a subtype;
  - delete effects are applied before add effects.
Known difference: Fast Downward's instantiator also drops groundings with no
effect on any changeable fact. None of our domains has one;
tools/check_fast_rollout.py compares the two sets on real rollouts.

Supported: conjunctive positive/negative preconditions, constants, literal
effects. Anything else raises Unsupported and the caller keeps pddlgym.
"""

import itertools

from ploi.structural import op_literals


class Unsupported(ValueError):
    """The domain uses a construct this engine does not handle."""


class TooManyActions(RuntimeError):
    """A state has more applicable actions than the configured limit."""


class _Schema:
    """One operator, with every variable resolved to a parameter slot (int)
    or to a constant's name (str)."""

    def __init__(self, predicate, op, constants):
        self.predicate = predicate
        self.params = [str(getattr(p, "name", p)) for p in op.params]
        self.types = [getattr(p, "var_type", None) for p in op.params]
        slots = {name: i for i, name in enumerate(self.params)}

        def spec(lit):
            if not hasattr(lit, "predicate"):
                raise Unsupported(f"{predicate.name}: {type(lit).__name__}")
            out = []
            for v in lit.variables:
                name = str(getattr(v, "name", v))
                if name in slots:
                    out.append(slots[name])
                elif name in constants:
                    out.append(name)
                else:
                    raise Unsupported(f"{predicate.name}: unbound {name}")
            return (lit.predicate.name, tuple(out))

        self.pos, self.neg, self.adds, self.dels = [], [], [], []
        for lit in op_literals(op.preconds):
            (self.neg if getattr(lit, "is_negative", False) else self.pos).append(spec(lit))
        for lit in op_literals(op.effects):
            anti = getattr(lit, "is_anti", False)
            positive = lit.predicate.inverted_anti if anti else lit.predicate
            name, args = spec(lit)
            (self.dels if anti else self.adds).append((name, args, positive))

    @staticmethod
    def ground(args, binding):
        return tuple(binding[a] if type(a) is int else a for a in args)


class ActionEngine:
    """Applicable actions of the current state, for ONE problem's objects."""

    def __init__(self, operators, constants=(), type_to_parent_types=None,
                 max_actions=None):
        constants = {str(getattr(c, "name", c)) for c in constants}
        self._schemas = [_Schema(p, op, constants) for p, op in operators.items()]
        self._by_name = {s.predicate.name: s for s in self._schemas}
        self._parents = type_to_parent_types or {}
        self.max_actions = max_actions
        fluent = {n for s in self._schemas for n, _, _ in s.adds + s.dels}
        # Which (schema, precondition) a new or a vanished fact can complete.
        self._pos_users, self._neg_users = {}, {}
        for s in self._schemas:
            for users, specs in ((self._pos_users, s.pos), (self._neg_users, s.neg)):
                for k, (name, _) in enumerate(specs):
                    users.setdefault(name, []).append((s, k))
        self._fluent = fluent
        self._literals = None        # the frozenset the engine is synced to
        self._objects = None

    # ── facts and their index ───────────────────────────────────────────────

    @staticmethod
    def _fact(lit):
        return (lit.predicate.name, tuple(v.name for v in lit.variables))

    def _reset(self, state):
        self._objects = {o.name: o for o in state.objects}
        self._object_set = state.objects
        # Candidate objects per declared type, subtypes included.
        self._of_type = {}
        for s in self._schemas:
            for t in s.types:
                if t not in self._of_type:
                    self._of_type[t] = {
                        o.name for o in state.objects
                        if t is None or o.var_type == t
                        or t in (self._parents.get(o.var_type) or ())}
        self._facts = {}             # predicate -> set of argument tuples
        self._index = {}             # (predicate, bound positions) -> {values: set of tuples}
        self._masks = {}             # predicate -> its indexed position tuples
        for lit in state.literals:
            name, args = self._fact(lit)
            self._facts.setdefault(name, set()).add(args)
        self._actions = {}           # (schema name, object names) -> ground Literal
        self._uses, self._blocked_by = {}, {}
        for s in self._schemas:
            self._extend(s, [None] * len(s.params), list(range(len(s.pos))))
        self._literals = state.literals

    def _matches(self, name, positions, values):
        """Facts of predicate `name` with `values` at `positions`."""
        facts = self._facts.get(name)
        if not facts:
            return ()
        if not positions:
            return facts
        key = (name, positions)
        table = self._index.get(key)
        if table is None:
            table = self._index[key] = {}
            self._masks.setdefault(name, []).append(positions)
            for args in facts:
                table.setdefault(tuple(args[i] for i in positions), set()).add(args)
        return table.get(values, ())

    def _set_fact(self, name, args, present):
        facts = self._facts.setdefault(name, set())
        (facts.add if present else facts.discard)(args)
        for positions in self._masks.get(name, ()):
            table = self._index[(name, positions)]
            values = tuple(args[i] for i in positions)
            if present:
                table.setdefault(values, set()).add(args)
            elif values in table:
                table[values].discard(args)

    # ── the join ────────────────────────────────────────────────────────────

    def _extend(self, s, binding, todo):
        """Record every applicable grounding of `s` extending `binding` that
        satisfies the positive preconditions `todo` (indices into s.pos). The
        precondition with the fewest matching facts is joined first."""
        best = None
        for k in todo:
            name, args = s.pos[k]
            positions, values = [], []
            for i, a in enumerate(args):
                v = a if type(a) is str else binding[a]
                if v is not None:
                    positions.append(i)
                    values.append(v)
            if len(positions) == len(args):
                if tuple(values) not in self._facts.get(name, ()):
                    return
                found, size = None, 0
            else:
                found = self._matches(name, tuple(positions), tuple(values))
                size = len(found)
                if not size:
                    return
            if best is None or size < best[0]:
                best = (size, k, args, found)
        if best is None:
            return self._fill_free(s, binding)
        _, k, args, found = best
        rest = [j for j in todo if j != k]
        if found is None:
            return self._extend(s, binding, rest)
        for fact in found:
            new = self._bind(s, binding, args, fact)
            if new is not None:
                self._extend(s, new, rest)

    def _bind(self, s, binding, args, fact):
        """`binding` with the literal's open slots taken from `fact`, or None
        if that contradicts it, repeats an object or breaks a type."""
        new = list(binding)
        for a, v in zip(args, fact):
            if type(a) is str:
                if a != v:
                    return None
            elif new[a] is None:
                if v in new or v not in self._of_type[s.types[a]]:
                    return None
                new[a] = v
            elif new[a] != v:
                return None
        return new

    def _fill_free(self, s, binding):
        """Parameters no positive precondition binds range over their type."""
        for j, v in enumerate(binding):
            if v is None:
                for o in self._of_type[s.types[j]]:
                    if o not in binding:
                        new = list(binding)
                        new[j] = o
                        self._fill_free(s, new)
                return
        self._record(s, tuple(binding))

    def _record(self, s, binding):
        key = (s.predicate.name, binding)
        if key in self._actions:
            return
        for name, args in s.neg:
            if s.ground(args, binding) in self._facts.get(name, ()):
                return
        self._actions[key] = s.predicate(*[self._objects[o] for o in binding])
        if self.max_actions is not None and len(self._actions) > self.max_actions:
            self._literals = None    # partially built: force a rebuild
            raise TooManyActions(f"more than {self.max_actions} applicable actions")
        # What this action depends on is a function of its key, so entries
        # left behind by a removed action are harmless when it returns.
        for specs, users in ((s.pos, self._uses), (s.neg, self._blocked_by)):
            for name, args in specs:
                if name in self._fluent:
                    users.setdefault((name, s.ground(args, binding)), set()).add(key)

    # ── public ──────────────────────────────────────────────────────────────

    def sync(self, state):
        """Bring the engine to `state`, from whatever state it was at."""
        if self._literals is None or state.objects is not self._object_set \
                and state.objects != self._object_set:
            return self._reset(state)
        if state.literals is self._literals:
            return
        gone = [self._fact(l) for l in self._literals - state.literals]
        come = [self._fact(l) for l in state.literals - self._literals]
        if any(name not in self._fluent for name, _ in itertools.chain(gone, come)):
            # Another problem with the same objects (the sequential evaluator
            # keeps one env): _uses does not track static facts.
            return self._reset(state)
        for fact in gone:
            self._set_fact(*fact, False)
        for fact in come:
            self._set_fact(*fact, True)
        self._literals = state.literals
        for facts, users in ((gone, self._uses), (come, self._blocked_by)):
            for fact in facts:
                for key in users.pop(fact, ()):
                    self._actions.pop(key, None)
        for facts, users, positive in ((come, self._pos_users, True),
                                       (gone, self._neg_users, False)):
            for name, fact in facts:
                for s, k in users.get(name, ()):
                    args = (s.pos if positive else s.neg)[k][1]
                    binding = self._bind(s, [None] * len(s.params), args, fact)
                    if binding is not None:
                        self._extend(s, binding, [j for j in range(len(s.pos))
                                                  if not (positive and j == k)])

    def applicable(self, state):
        """The applicable ground actions of `state`, as a list of Literals."""
        self.sync(state)
        return list(self._actions.values())

    def is_applicable(self, state, action):
        self.sync(state)
        return (action.predicate.name,
                tuple(v.name for v in action.variables)) in self._actions

    def successor(self, state, action):
        """`state` after `action`; the same object if it is not applicable
        (pddlgym's behaviour without raise_error_on_invalid_action)."""
        if not self.is_applicable(state, action):
            return state
        s = self._by_name[action.predicate.name]
        binding = [v.name for v in action.variables]
        literals = set(state.literals)
        for effects, change in ((s.dels, literals.discard), (s.adds, literals.add)):
            for _, args, predicate in effects:
                change(predicate(*[self._objects[o] for o in s.ground(args, binding)]))
        return state.with_literals(literals)


def install(env, max_actions=None):
    """Make `env` (possibly gym-wrapped) answer all_ground_literals and step
    through an ActionEngine. Returns the engine.

    Patches this INSTANCE only, after which every existing caller - the
    executors, the monitors, the goal check - runs unchanged. Raises
    Unsupported for domains outside the engine's fragment.
    """
    base = env.unwrapped
    domain = base.domain
    space = base.action_space
    if any(getattr(p, "is_derived", False) for p in domain.predicates.values()):
        raise Unsupported("derived predicates")
    engine = ActionEngine(space._action_predicate_to_operators, domain.constants,
                          domain.type_to_parent_types, max_actions=max_actions)

    def all_ground_literals(state, valid_only=True, **_):
        # **_: the project's pddlgym fork takes reground=; nothing to redo here.
        assert valid_only
        return engine.applicable(state)

    def step(action):
        result = base._get_new_state_info(engine.successor(base.get_state(), action))
        base.set_state(result[0])
        return result

    space.all_ground_literals = all_ground_literals
    base.step = step
    return engine
