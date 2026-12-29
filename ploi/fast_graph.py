"""Incremental construction of the state graph (C1, C2).

`_state_to_graph_ltp` rebuilds every node and edge in Python for every state.
Between two states of a rollout an action changes a handful of facts, and on
large problems nearly all facts never change (Miconic's floor order: 20,000 of
20,081 on the largest IPC 2023 problem). GraphBuilder is created once per
problem, keeps everything a fact contributes, and per state touches only the
facts and actions that changed; the arrays themselves are then assembled with
numpy.

The output is byte-identical to _state_to_graph_ltp - same node order, edge
order, dtypes and shapes - for every featurization (per_domain, union,
structural, all lifted modes, and the --relaxed-plan / --goal-regression /
--goal-protect columns on top of any of them), so models trained on the old graphs run
unchanged. tests/test_fast_rollout.py and tools/check_fast_rollout.py compare
every array.

How the pieces map to the reference builder:
  - facts are kept sorted by repr (a bisect insert/delete per change), so a
    fact's node index is n_objects + its rank;
  - each fact, goal atom and action gets a permanent id with its edge
    contributions stored once; per state an id -> node index table turns them
    into rows;
  - action-object edges depend only on (schema, slot), so their flags are
    computed once per slot and applied to every candidate object;
  - the lifted layer, the goal nodes, the role edges and the edges of facts no
    action changes are sorted once and merged into each state's edges.
"""

import itertools
from bisect import bisect_left

import numpy as np

from ploi.structural import op_literals


class NodeTable:
    """The node index -> entity mapping of one graph, like the dict
    _state_to_graph_ltp returns, without building that dict per state."""

    def __init__(self, objects, literals, tail, object_index, decode_steps):
        self._objects, self._literals, self._tail = objects, literals, tail
        self.object_index = object_index     # object -> node, constant per problem
        self.decode_steps = decode_steps     # build_grounding_prefix_map's, per problem

    def __len__(self):
        return len(self._objects) + len(self._literals) + len(self._tail)

    def __getitem__(self, i):
        for part in (self._objects, self._literals, self._tail):
            if i < len(part):
                return part[i]
            i -= len(part)
        raise KeyError(i)

    def items(self):
        i = 0
        for part in (self._objects, self._literals, self._tail):
            for entity in part:
                yield i, entity
                i += 1


class GraphBuilder:
    """Builds the graphs of ONE problem's states."""

    def __init__(self, objects, goal, action_space, graph_metadata):
        from ploi.datautils_ltp import wrap_goal_literal, _feature_index
        md = graph_metadata
        self._N, self._E = md['node_feature_to_index'], md['edge_feature_to_index']
        self._nf, self._ef = md['num_node_features'], md['num_edge_features']
        self._unknown = md.get('allow_unknown_symbols', False)
        self._lookup = lambda table, key: _feature_index(table, key, self._unknown)
        self._space = action_space
        self._md, self._goal_state = md, goal
        self._kp, self._ka = md.get('max_pred_arity'), md.get('max_action_arity')
        self._objects = sorted(objects)
        self._object_index = {o: i for i, o in enumerate(self._objects)}
        self._decode_steps = {}
        self._node_of = {o.name: i for i, o in enumerate(self._objects)}
        self._actions = list(action_space)
        self._arity = max([a.arity for a in self._actions] + [0])
        n_obj = len(self._objects)

        self._spec = md.get('lifted_spec')
        self._components = frozenset()
        self._lifted_keys = []
        if self._spec:
            from ploi.lifted_layer import lifted_node_keys, spec_components
            self._components = spec_components(self._spec)
            self._lifted_keys = lifted_node_keys(self._spec)

        self._goal = sorted(op_literals(goal), key=repr)
        self._wrapped = [wrap_goal_literal(g) for g in self._goal]
        # Tail = every node after the facts, in the reference order. Its
        # entities never change; only its offset does.
        self._tail = self._wrapped + self._lifted_keys + self._actions
        self._goal_pos = {self._key(g): i for i, g in enumerate(self._goal)}
        self._action_pos = {a.name: len(self._goal) + len(self._lifted_keys) + i
                            for i, a in enumerate(self._actions)}

        # ── node features ───────────────────────────────────────────────────
        self._obj_nodes = np.zeros((n_obj, self._nf), np.uint8)
        for i, o in enumerate(self._objects):
            self._flag(self._obj_nodes, i, self._lookup(self._N, o.var_type))
            if 'object_node' in self._N:
                self._flag(self._obj_nodes, i, self._N['object_node'])
        self._tail_nodes = np.zeros((len(self._tail), self._nf), np.uint8)
        for i, g in enumerate(self._wrapped):
            self._tail_nodes[i] = self._literal_row(g)
            if 'goal_pred' in self._N:
                self._tail_nodes[i, self._N['goal_pred']] = 1
        for a in self._actions:
            row = self._action_pos[a.name]
            self._tail_nodes[row, self._N['action_node']] = 1
            self._flag(self._tail_nodes, row, self._lookup(self._N, a))
        if self._spec:
            self._lifted_nodes()

        # ── edges that never change, relative to the tail ───────────────────
        # Triples (a, b, feature); a side in the tail is stored as
        # -(position + 1) and resolved once the number of facts is known.
        self._fixed = []
        for i, g in enumerate(self._wrapped):
            self._literal_edges(self._fixed, -(i + 1), g)
        self._n_goal_edges = len(self._fixed)
        if self._spec:
            self._lifted_edges()
        # Goal atoms' own edges share node pairs with the achieves_goal edges;
        # everything else here goes into the presorted static block.
        n_goal_edges = self._n_goal_edges
        fixed = np.array(self._fixed, np.int64).reshape(-1, 3)
        self._goal_edges, self._fixed = fixed[:n_goal_edges], fixed[n_goal_edges:]
        self._slots = [self._slot_plan(a) for a in self._actions]
        self._slot_of = {a.name: plan for a, plan in zip(self._actions, self._slots)}
        self._effects = {a.name: self._effect_plan(a) for a in self._actions}

        # ── facts seen so far: permanent id -> stored contributions ─────────
        self._ids, self._entities = {}, []
        self._rows = np.zeros((0, self._nf), np.uint8)
        self._static_types = np.zeros((0, 4), np.int64)   # id, object, symbol, feature
        self._edge_pool = np.zeros((0, 3), np.int64)
        self._pool_start = np.zeros(0, np.int64)
        self._pool_len = np.zeros(0, np.int64)
        self._id_of_key = {}
        self._sorted, self._order = [], np.zeros(0, np.int64)
        self._literals = frozenset()
        self._fluent = {name for plan in self._effects.values() for _, name, _ in plan}
        self._is_static = np.zeros(0, bool)
        self._static_block = None           # built on demand, dropped if a static fact changes

        # ── actions seen so far ─────────────────────────────────────────────
        self._first_slot, self._n_slots = {}, 0
        for a in self._actions:
            self._first_slot[a.name] = self._n_slots
            self._n_slots += len(self._slot_of[a.name])
        self._action_id = {}
        self._pool_slots, self._pool_achieves, self._pool_deletes = _Pool(1), _Pool(2), _Pool(2)
        self._key_index, self._fact_of_key = {}, _Column()      # deleted facts, seen or not
        self._lower_name = {}
        for i, o in enumerate(self._objects):
            self._lower_name.setdefault(o.name.lower(), []).append(i)

    # ── helpers ─────────────────────────────────────────────────────────────

    @staticmethod
    def _key(lit):
        return (lit.predicate.name, tuple(v.name for v in lit.variables))

    @staticmethod
    def _flag(rows, i, column):
        if column is not None:
            rows[i, column] = 1

    def _literal_row(self, lit):
        row = np.zeros(self._nf, np.uint8)
        row[self._N['predicate_node']] = 1
        column = self._lookup(self._N, lit.predicate)
        if column is not None:
            row[column] = 1
        return row

    def _literal_edges(self, out, node, lit):
        """Literal <-> argument objects, and literal <-> its predicate symbol."""
        for i, v in enumerate(lit.variables):
            column = self._lookup(self._E, 'pred_pos_' + str(i))
            if column is not None:
                out.append((node, self._object_index[v], column))
        if self._spec:
            name = lit.predicate.name
            if name.startswith("WANT"):
                name = name[len("WANT"):]
            symbol = self._symbol_pos().get(name)
            if symbol is not None:
                out.append((node, -(symbol + 1), self._E["instance_of"]))

    def _symbol_pos(self):
        """predicate name -> position of its symbol node in the tail."""
        if not hasattr(self, '_symbols'):
            start = len(self._goal)
            position = {k: start + i for i, k in enumerate(self._lifted_keys)}
            from ploi.lifted_layer import pred_node_key
            self._symbols = {p: position[pred_node_key(p)]
                             for p in self._spec["pred_order"]}
        return self._symbols

    # ── the lifted layer, taken from lifted_layer.py's own functions ────────

    def _lifted_nodes(self):
        from ploi.lifted_layer import (add_lifted_node_features, add_chain_node_features)
        self._tail_index = {e: i for i, e in enumerate(self._tail)}
        add_lifted_node_features(self._tail_nodes, self._lifted_keys, self._spec,
                                 self._tail_index, self._N, self._kp)
        if 'goal' in self._components:
            # state_literals = the goal itself: every goal counts as reached, so
            # only the schemas' goal-distance flags are written. The per-object
            # 'goal_relevant_obj' depends on the state and is set in build().
            add_chain_node_features(self._tail_nodes, self._spec, self._actions,
                                    self._goal, self._goal, self._tail_index, self._N)

    def _lifted_edges(self):
        from ploi.lifted_layer import (add_lifted_layer_edges, declared_type)
        recorder = {}
        class _Record(dict):
            def __setitem__(_, key, value):
                recorder[key] = value
        add_lifted_layer_edges(_Record(), [], self._actions, self._spec,
                               self._tail_index, self._E, self._kp, self._ka)
        # The recorder holds both directions; keep one, build() mirrors.
        seen = set()
        for (a, b, f) in recorder:
            if (b, a, f) not in seen:
                seen.add((a, b, f))
                self._fixed.append((-(a + 1), -(b + 1), f))
        symbols = self._symbol_pos()
        type_preds = self._spec.get("type_preds") or {}
        for i, o in enumerate(self._objects):
            name = type_preds.get(declared_type(o))
            if name in symbols:
                self._fixed.append((i, -(symbols[name] + 1), self._E["has_type"]))

    # ── per schema ──────────────────────────────────────────────────────────

    def _slot_plan(self, action):
        """For each parameter slot: the flags of its action-object edge, and its
        binding edges [(tail pos, feature)]. Mirrors the marker loop and
        _get_precondition_satisfaction_position of _state_to_graph_ltp; its
        pruning pass (an edge with exactly two flags is dropped) is in build()."""
        op = self._space[action]
        lifted = {k: len(self._goal) + i for i, k in enumerate(self._lifted_keys)}
        type_occ = (self._spec or {}).get('type_occ', {}).get(action.name, {})
        plans = []
        for position, param in enumerate(op.params):
            flags, bind = set(), []
            marker = self._lookup(self._E, 'pos_' + str(position))
            if marker is not None:
                flags |= {self._E['action_object'], marker}
            satisfied = []
            for k, pre in enumerate(op.preconds.literals):
                hits = 1 if not pre.variables else sum(1 for v in pre.variables if v == param)
                if hits:
                    satisfied.append(k)
                    column = self._lookup(self._E, str(pre.predicate) + str(
                        0 if not pre.variables else position + 1))
                    if column is not None:
                        flags.add(column)
            if 'bind' in self._components:
                from ploi.lifted_layer import occ_node_key
                feature = self._E[f'bind_slot_{min(position, self._ka - 1)}']
                occurrences = satisfied + ([type_occ[position]] if position in type_occ else [])
                bind = [(lifted[occ_node_key(action.name, k)], feature) for k in occurrences
                        if occ_node_key(action.name, k) in lifted]
            plans.append((sorted(flags), bind))
        return plans

    def _effect_plan(self, action):
        """[(is_delete, predicate name, argument slots or constant names)]."""
        op = self._space[action]
        slots = {str(getattr(p, "name", p)): i for i, p in enumerate(op.params)}
        plan = []
        for lit in op_literals(getattr(op, "effects", None)):
            args = [slots.get(str(getattr(v, "name", v)), str(getattr(v, "name", v)))
                    for v in lit.variables]
            plan.append((bool(getattr(lit, "is_anti", False)), lit.predicate.name, args))
        return plan

    # ── facts ───────────────────────────────────────────────────────────────

    def _register(self, literals):
        """Give new facts an id and store what they contribute."""
        rows, edges, lengths, types, static = [], [], [], [], []
        for lit in literals:
            i = len(self._entities)
            self._ids[lit] = i
            key = self._key(lit)
            self._id_of_key[key] = i
            if key in self._key_index:
                self._fact_of_key.set(self._key_index[key], i)
            static.append(lit.predicate.name not in self._fluent)
            self._entities.append(lit)
            rows.append(self._literal_row(lit))
            own = []
            self._literal_edges(own, 0, lit)
            if self._spec and len(lit.variables) == 1:
                # A static unary fact is a type written as a predicate.
                info = self._spec["predicates"].get(lit.predicate.name)
                if info and info["arity"] == 1 and info["static"]:
                    types.append((i, self._object_index[lit.variables[0]],
                                  -(self._symbol_pos()[lit.predicate.name] + 1),
                                  self._E["has_type"]))
            edges.extend((i, b, f) for _, b, f in own)
            lengths.append(len(own))
        if not rows:
            return
        self._rows = np.concatenate([self._rows, np.array(rows, np.uint8)])
        self._is_static = np.concatenate([self._is_static, np.array(static, bool)])
        base = len(self._edge_pool)
        self._edge_pool = np.concatenate(
            [self._edge_pool, np.array(edges, np.int64).reshape(-1, 3)])
        lengths = np.array(lengths, np.int64)
        self._pool_start = np.concatenate(
            [self._pool_start, base + np.cumsum(lengths) - lengths])
        self._pool_len = np.concatenate([self._pool_len, lengths])
        self._static_types = np.concatenate(
            [self._static_types, np.array(types, np.int64).reshape(-1, 4)])

    def _sync(self, state):
        """Update the sorted fact list from the previous state to this one."""
        if state.literals is self._literals:
            return
        gone = self._literals - state.literals
        come = state.literals - self._literals
        self._register([l for l in come if l not in self._ids])
        if any(l.predicate.name not in self._fluent for l in itertools.chain(come, gone)):
            self._static_block = None
        if len(come) + len(gone) > 64:
            pairs = sorted((repr(l), self._ids[l]) for l in state.literals)
            self._sorted = [r for r, _ in pairs]
            self._order = np.array([i for _, i in pairs], np.int64)
        else:
            for lit in gone:
                at = bisect_left(self._sorted, repr(lit))
                del self._sorted[at]
                self._order = np.delete(self._order, at)
            for lit in come:
                at = bisect_left(self._sorted, repr(lit))
                self._sorted.insert(at, repr(lit))
                self._order = np.insert(self._order, at, self._ids[lit])
        self._literals = state.literals

    # ── one state ───────────────────────────────────────────────────────────

    def build(self, state, groundings):
        """(graph dict, NodeTable) for `state`, whose applicable actions are
        `groundings`: what state_to_graph_wrapper returns at test time."""
        self._sync(state)
        n_obj, n_fact, n_tail = len(self._objects), len(self._order), len(self._tail)
        tail = n_obj + n_fact
        n_nodes = tail + n_tail
        nodes = np.concatenate([self._obj_nodes, self._rows[self._order], self._tail_nodes])
        node_of_id = np.full(len(self._entities), -1, np.int64)
        node_of_id[self._order] = n_obj + np.arange(n_fact)

        reached = [self._id_of_key.get(self._key(g), -1) for g in self._goal]
        unmet = [i for i, k in enumerate(reached) if k < 0 or node_of_id[k] < 0]
        if 'goal' in self._components:
            column = self._N["goal_relevant_obj"]
            for i in unmet:
                for v in self._goal[i].variables:
                    nodes[self._object_index[v], column] = 1
        if 'settle' in self._components:
            from ploi.lifted_layer import goal_settled_objects
            for o in goal_settled_objects(state.literals, self._goal):
                if o in self._object_index:
                    nodes[self._object_index[o], self._N["goal_settled_obj"]] = 1
        marked = self._planning_features(state, groundings, nodes, tail, set(unmet))

        def resolve(ends):
            return np.where(ends < 0, tail - ends - 1, ends)

        # Slice 0: the facts that can change, goal atoms, effect edges. What
        # never changes is one presorted block, merged in below.
        fluent = self._order[~self._is_static[self._order]]
        take = _spans(self._pool_start[fluent], self._pool_len[fluent])
        facts = self._edge_pool[take]
        a = [node_of_id[facts[:, 0]], resolve(self._goal_edges[:, 0])]
        b = [resolve(facts[:, 1]), resolve(self._goal_edges[:, 1])]
        f = [facts[:, 2], self._goal_edges[:, 2]]
        slices = [[a, b, f]] + [[[], [], []] for _ in range(self._arity - 1)]

        acting = self._action_ids(groundings)
        if 'eff' in self._components:
            open_goal = np.zeros(len(self._goal), bool)
            open_goal[unmet] = True
            hits = self._pool_achieves.rows(acting)
            hits = hits[open_goal[hits[:, 1]]]
            a.append(hits[:, 0]); b.append(tail + hits[:, 1])
            f.append(np.full(len(hits), self._E["achieves_goal"]))
            hits = self._pool_deletes.rows(acting)
            fact = self._fact_of_key.array()[hits[:, 1]]
            node = np.where(fact >= 0, node_of_id[fact], -1) if len(node_of_id) else fact
            true_now = node >= 0
            a.append(hits[true_now, 0]); b.append(node[true_now])
            f.append(np.full(int(true_now.sum()), self._E["deletes_true"]))

        # Action-object and binding edges: one set of flags per (schema, slot),
        # for every object that fills the slot in some applicable action.
        fills = np.zeros(self._n_slots * n_obj, bool)
        fills[self._pool_slots.rows(acting)[:, 0]] = True
        fills = fills.reshape(self._n_slots, n_obj)
        for name, first in self._first_slot.items():
            action_node = tail + self._action_pos[name]
            for position, (flags, bind) in enumerate(self._slot_of[name]):
                objects = np.flatnonzero(fills[first + position])
                if not len(objects):
                    continue
                a, b, f = slices[position]

                def connect(node, ends, column):
                    a.append(np.full(len(ends), node)); b.append(ends)
                    f.append(np.full(len(ends), column))

                # Columns that hold for some of the objects only.
                extra = []
                for column, slots in marked:
                    names = slots.get((name.lower(), position))
                    if names:
                        on = np.zeros(n_obj, bool)
                        on[[i for o in names for i in self._lower_name.get(o, ())]] = True
                        extra.append((column, on[objects]))
                # The reference drops an edge whose only two flags are the
                # action-object and position markers.
                count = len(flags) + sum(on.astype(int) for _, on in extra)
                kept = np.broadcast_to(np.asarray(count) != 2, len(objects))
                for column in flags:
                    connect(action_node, objects[kept], column)
                for column, on in extra:
                    connect(action_node, objects[kept & on], column)
                for p, column in bind:
                    connect(tail + p, objects, column)

        senders, receivers, blocks = [], [], []
        for k, (a, b, f) in enumerate(slices):
            rows = np.zeros(0, np.int64)
            block = np.zeros((0, self._ef), np.uint8)
            if a:
                rows, block = _edge_rows(np.concatenate(a), np.concatenate(b),
                                         np.concatenate(f), n_nodes, self._ef)
            if k == 0:
                rows, block = self._merge_static(rows, block, node_of_id, tail, n_nodes)
            senders.append(rows // n_nodes); receivers.append(rows % n_nodes)
            blocks.append(block)
        empty = np.zeros(0, np.int64)
        edges = np.concatenate(blocks) if blocks else np.zeros((0, self._ef), np.uint8)
        one = lambda value, dtype=np.int64: np.array([value], dtype)
        graph = {
            'n_node': one(n_nodes),
            'action_scores': np.zeros((1, len(self._actions))),
            'action_object_scores': np.zeros((self._arity, n_obj)),
            'n_parameters': one(self._arity),
            'n_action': one(len(self._actions)),
            'n_object': one(n_obj),
            'n_non_action_nodes': one(n_nodes - len(self._actions)),
            'nodes': nodes,
            'receivers': np.concatenate(receivers) if receivers else empty,
            'senders': np.concatenate(senders) if senders else empty,
            'n_edge': one(len(edges)),
            'edges': edges,
            'goal_dist': one(-1, np.float64),
            'globals': np.zeros((1, self._nf)),
        }
        return graph, NodeTable(self._objects, _Facts(self._entities, self._order),
                                self._tail, self._object_index, self._decode_steps)

    def _planning_features(self, state, groundings, nodes, tail, unmet):
        """--relaxed-plan / --goal-regression / --goal-protect: writes their node
        columns, returns [(edge column, {(schema, slot): object names})]."""
        md, marked = self._md, []

        def by_slot(actions):
            slots = {}
            for name, *args in actions:
                for position, o in enumerate(args):
                    slots.setdefault((name, position), set()).add(o)
            return slots

        if md.get('relaxed_plan') or md.get('goal_regression'):
            from ploi import relaxed_plan as rp
            helpful, distance, enables = rp.state_info(state, self._goal_state, self._space)
            for switch, actions, node_column, edge_column in (
                    ('goal_regression', enables, 'gr_schema_enables', 'gr_enables'),
                    ('relaxed_plan', helpful, 'rp_schema_helpful', 'rp_helpful')):
                if not md.get(switch):
                    continue
                if not md.get('rp_edges_only'):
                    schemas = {h[0] for h in actions}
                    for a in self._actions:
                        if str(a.name).lower() in schemas:
                            nodes[tail + self._action_pos[a.name], self._N[node_column]] = 1
                marked.append((self._E[edge_column], by_slot(actions)))
            if md.get('relaxed_plan'):
                for i, g in enumerate(self._goal):
                    d = distance.get(rp._key(g.predicate.name, g.variables))
                    if d is not None:
                        nodes[tail + i, self._N[rp.goal_bucket(d)]] = 1
        if md.get('goal_protect'):
            reached = {k for k, i in self._goal_pos.items() if i not in unmet}
            undoing = []
            for g in groundings if reached else ():
                names = tuple(v.name for v in g.variables)
                if any(is_delete and (predicate, tuple(
                        names[x] if type(x) is int else x for x in args)) in reached
                       for is_delete, predicate, args in self._effects[g.predicate.name]):
                    undoing.append((g.predicate.name.lower(), *(n.lower() for n in names)))
            marked.append((self._E['gp_deletes_goal'], by_slot(undoing)))
        return marked

    # ── actions seen so far, like the facts: an id and what they contribute ──

    def _action_ids(self, groundings):
        """Permanent ids of the applicable actions; new ones are registered."""
        known, ids = self._action_id, []
        for g in groundings:
            i = known.get(g)
            if i is None:
                i = known[g] = len(known)
                self._register_action(g)
            ids.append(i)
        return np.array(ids, np.int64)

    def _register_action(self, g):
        n_obj = len(self._objects)
        names = tuple(v.name for v in g.variables)
        nodes = [self._node_of[o] for o in names]
        first = self._first_slot[g.predicate.name]
        self._pool_slots.add([((first + k) * n_obj + o,) for k, o in enumerate(nodes)])
        achieves, deletes = [], []
        for is_delete, predicate, args in self._effects[g.predicate.name]:
            values = tuple(names[x] if type(x) is int else x for x in args)
            key = (predicate, values)
            if is_delete:
                # The fact may not have been seen yet: refer to its key.
                k = self._key_index.get(key)
                if k is None:
                    k = self._key_index[key] = len(self._key_index)
                    self._fact_of_key.append(self._id_of_key.get(key, -1))
                deletes.extend((self._node_of[o], k) for o in values)
            elif key in self._goal_pos:
                achieves.extend((self._node_of[o], self._goal_pos[key]) for o in values)
        self._pool_achieves.add(achieves)
        self._pool_deletes.add(deletes)

    # ── the part of slice 0 that never changes ──────────────────────────────

    def _merge_static(self, rows, block, node_of_id, tail, n_nodes):
        """The edges of static facts and of the lifted layer, merged into the
        sorted `rows`. Facts keep their relative order whatever else is true,
        so the block is sorted once and only renumbered per state."""
        n_obj = len(self._objects)
        if self._static_block is None:
            ids = self._order[self._is_static[self._order]]
            compact = np.full(len(self._entities), -1, np.int64)
            compact[ids] = n_obj + np.arange(len(ids))
            end = n_obj + len(ids)
            facts = self._edge_pool[_spans(self._pool_start[ids], self._pool_len[ids])]
            types = self._static_types[compact[self._static_types[:, 0]] >= 0]
            to = lambda x: np.where(x < 0, end - x - 1, x)
            a = np.concatenate([compact[facts[:, 0]], to(self._fixed[:, 0]), types[:, 1]])
            b = np.concatenate([to(facts[:, 1]), to(self._fixed[:, 1]), to(types[:, 2])])
            f = np.concatenate([facts[:, 2], self._fixed[:, 2], types[:, 3]])
            n = end + len(self._tail)
            pair, features = _edge_rows(a, b, f, n, self._ef)
            self._static_block = (ids, pair // n, pair % n, features)
        ids, s, r, features = self._static_block
        if not len(s):
            return rows, block
        number = np.concatenate([np.arange(n_obj), node_of_id[ids],
                                 tail + np.arange(len(self._tail))])
        static = number[s] * n_nodes + number[r]
        at = np.searchsorted(static, rows)
        both = np.zeros(len(rows), bool)
        inside = at < len(static)
        both[inside] = static[at[inside]] == rows[inside]
        if both.any():
            features = features.copy()
            features[at[both]] |= block[both]
            rows, block, at = rows[~both], block[~both], at[~both]
        if not len(rows):
            return static, features
        slot = at + np.arange(len(rows))
        old = np.ones(len(static) + len(rows), bool)
        old[slot] = False
        out_rows = np.empty(len(old), np.int64)
        out_rows[slot], out_rows[old] = rows, static
        # Whole rows as single items: one copy per edge instead of per flag.
        as_items = lambda m: np.ascontiguousarray(m).view(f"V{self._ef}")[:, 0]
        out = np.empty((len(old), self._ef), np.uint8)
        items = as_items(out)
        items[slot], items[old] = as_items(block), as_items(features)
        return out_rows, out


def _spans(start, length):
    """Concatenated ranges start[i] .. start[i] + length[i]."""
    return np.repeat(start - (np.cumsum(length) - length), length) + np.arange(int(length.sum()))


def _edge_rows(a, b, f, n_nodes, width):
    """Undirected edges (a, b) with feature f, as sorted pair codes and flags."""
    pair = np.concatenate([a * n_nodes + b, b * n_nodes + a])
    rows, where = np.unique(pair, return_inverse=True)
    block = np.zeros((len(rows), width), np.uint8)
    block[where, np.concatenate([f, f])] = 1
    return rows, block


class _Column:
    """A list of ints that is mostly read as an array."""

    def __init__(self):
        self._list, self._array = [], None

    def append(self, value):
        self._list.append(value)
        self._array = None

    def set(self, i, value):
        self._list[i] = value
        self._array = None

    def array(self):
        if self._array is None:
            self._array = np.array(self._list, np.int64)
        return self._array


class _Pool:
    """Rows of `width` ints owned by consecutive ids, gathered for many ids at once."""

    def __init__(self, width):
        self._width = width
        self._rows = np.zeros((0, width), np.int64)
        self._start, self._length = np.zeros(0, np.int64), np.zeros(0, np.int64)
        self._new, self._new_length = [], []

    def add(self, rows):
        self._new.extend(rows)
        self._new_length.append(len(rows))

    def rows(self, ids):
        if self._new_length:
            length = np.array(self._new_length, np.int64)
            self._start = np.concatenate([self._start, len(self._rows) + np.cumsum(length) - length])
            self._length = np.concatenate([self._length, length])
            self._rows = np.concatenate(
                [self._rows, np.array(self._new, np.int64).reshape(-1, self._width)])
            self._new, self._new_length = [], []
        return self._rows[_spans(self._start[ids], self._length[ids])]


class _Facts:
    """The facts of one state in node order, looked up on demand."""

    def __init__(self, entities, order):
        self._entities, self._order = entities, order

    def __len__(self):
        return len(self._order)

    def __getitem__(self, i):
        return self._entities[self._order[i]]

    def __iter__(self):
        return (self._entities[i] for i in self._order)
