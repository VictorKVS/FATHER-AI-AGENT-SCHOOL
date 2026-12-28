"""FTR-EDU-SRC-B03-CH04 / DP-00. Planning in a known finite MDP.

Inputs: same transitions as MDP-00; discount, tolerance, iteration budget.
Outputs: value table, deterministic policy, Bellman residual, work counters.
Source: Sutton & Barto (2018), ch. 4, §§4.1–4.6.
Scope: synthetic local reference, no LLM training, no external calls.
Run: python dp_reference.py
"""
from dataclasses import dataclass
import json
import math
import unittest
from mdp_reference import P, solve, choose, evaluate

@dataclass
class Work:
    backups: int = 0
    outcome_terms: int = 0
    sweeps: int = 0

def check(model, gamma, tol, limit):
    if not (math.isfinite(gamma) and 0 <= gamma < 1 and
            math.isfinite(tol) and tol > 0 and
            type(limit) is int and limit > 0):
        raise ValueError("invalid discount, tolerance or iteration budget")
    if not model:
        raise ValueError("empty model")
    for actions in model.values():
        for outcomes in actions.values():
            if (not outcomes or not all(0 <= p <= 1 and nxt in model and
                    math.isfinite(r) for p, nxt, r in outcomes)
                    or not math.isclose(sum(p for p, _, _ in outcomes), 1.,
                                        rel_tol=0., abs_tol=1e-12)):
                raise ValueError("invalid transition")

def action_value(model, values, s, a, gamma, work=None):
    if a not in model[s]:
        raise ValueError("prohibited action")
    outcomes = model[s][a]
    if work is not None:
        work.outcome_terms += len(outcomes)
    return sum(p * (r + gamma * values[nxt]) for p, nxt, r in outcomes)

def optimal_backup(model, values, s, gamma, work=None):
    if not model[s]:
        return 0.
    if work is not None:
        work.backups += 1
    return max(action_value(model, values, s, a, gamma, work) for a in model[s])

def residual(model, values, gamma, policy=None, work=None):
    # Residual evaluated against the current (not previous) vector.
    # Work counts diagnostic outcome terms, but not a vector-changing backup.
    return max(abs(values[s] - (action_value(model, values, s, policy[s], gamma, work)
                if policy is not None and model[s] else
                max((action_value(model, values, s, a, gamma, work)
                    for a in model[s]), default=0.))) for s in model)

def greedy(model, values, gamma, work=None, old=None):
    policy = {}
    for s, actions in model.items():
        if not actions:
            continue
        q = {a: action_value(model, values, s, a, gamma, work) for a in actions}
        best = max(q, key=q.get)
        if old is not None and old[s] in q and q[old[s]] == q[best]:
            best = old[s]  # preserve true ties to avoid needless switching
        policy[s] = best
    return policy

def policy_evaluation(model, policy, gamma=.9, tol=1e-10, limit=10000,
                      work=None):
    check(model, gamma, tol, limit)
    nonterminal = {s for s, actions in model.items() if actions}
    if set(policy) != nonterminal or any(a not in model[s] for s, a in policy.items()):
        raise ValueError("policy must contain only permitted actions")
    work = work if work is not None else Work()
    values = dict.fromkeys(model, 0.)
    for _ in range(limit):
        nxt = dict.fromkeys(model, 0.)
        for s in policy:
            nxt[s] = action_value(model, values, s, policy[s], gamma, work)
            work.backups += 1
        values = nxt
        work.sweeps += 1
        if residual(model, values, gamma, policy, work) <= tol:
            return values
    raise RuntimeError("evaluation budget exhausted: not converged")

def policy_iteration(model, gamma=.9, tol=1e-10, limit=10000, rounds=1000):
    check(model, gamma, tol, limit)
    if type(rounds) is not int or rounds <= 0:
        raise ValueError("invalid outer iteration budget")
    work = Work()
    policy = {s: next(iter(actions)) for s, actions in model.items() if actions}
    history = []
    for _ in range(rounds):
        v = policy_evaluation(model, policy, gamma, tol, limit, work)
        history.append(dict(v))
        improved = greedy(model, v, gamma, work, policy)
        if improved == policy:
            err = residual(model, v, gamma, work=work)
            if err > tol:
                raise RuntimeError("stable policy but residual above tolerance")
            return v, policy, work, history
        policy = improved
    raise RuntimeError("policy improvement budget exhausted")

def value_iteration(model, gamma=.9, tol=1e-10, limit=10000,
                    order=None):
    check(model, gamma, tol, limit)
    states = [s for s, actions in model.items() if actions]
    if order is not None and (len(order) != len(states) or set(order) != set(states)):
        raise ValueError("in-place order must cover every nonterminal state")
    v = dict.fromkeys(model, 0.)
    work = Work()
    history = [dict(v)]
    for _ in range(limit):
        if order is None:
            v = {s: optimal_backup(model, v, s, gamma, work) for s in model}
        else:
            for s in order:
                v[s] = optimal_backup(model, v, s, gamma, work)
        work.sweeps += 1
        history.append(dict(v))
        if residual(model, v, gamma, work=work) <= tol:
            return v, greedy(model, v, gamma, work), work, history
    raise RuntimeError("value iteration budget exhausted: not converged")

CYCLIC = {"loop": {"exit": [(1., "terminal", 2.)], "stay": [(1., "loop", 1.)]},
          "terminal": {}}
GAMMA = .9
TOL = 1e-10

class DPTests(unittest.TestCase):
    def test_fixed_policy(self):
        stop = {s: "stop" for s, actions in P.items() if actions}
        self.assertEqual(policy_evaluation(P, stop), dict.fromkeys(P, 0.))
        one = {"two":"search", "one":"stop", "verified":"publish"}
        v = policy_evaluation(P, one)
        self.assertAlmostEqual(v["two"], 4.4)
    def test_value_iteration_oracle(self):
        v, pi, _, _ = value_iteration(P)
        q = solve(GAMMA)
        self.assertEqual(pi, choose(q))
        for s in P:
            self.assertAlmostEqual(v[s], max(q[s].values(), default=0.))
    def test_policy_iteration_oracle(self):
        v, pi, _, history = policy_iteration(P)
        self.assertEqual(pi, choose(solve(GAMMA)))
        self.assertAlmostEqual(v["two"], 5.984)
        for previous, nxt in zip(history, history[1:]):
            self.assertTrue(all(nxt[s] >= previous[s] - 1e-9 for s in P))
    def test_reverse_sweep(self):
        v, pi, work, _ = value_iteration(P, order=["verified","one","two"])
        self.assertEqual(pi, choose(solve(GAMMA)))
        self.assertAlmostEqual(v["two"], 5.984)
        self.assertLess(work.backups, value_iteration(P)[2].backups)
    def test_cycle(self):
        for method in (value_iteration, policy_iteration):
            v, pi, _, _ = method(CYCLIC)
            self.assertEqual(pi["loop"], "stay")
            self.assertLessEqual(abs(v["loop"] - 10), TOL/(1-GAMMA)+1e-12)
            self.assertEqual(v["terminal"], 0.)
    def test_residual_bound(self):
        for method in (value_iteration, policy_iteration):
            v, pi, _, _ = method(P)
            self.assertLessEqual(residual(P, v, GAMMA), TOL)
            self.assertAlmostEqual(evaluate(pi, GAMMA)[1], .84)
    def test_low_discount(self):
        for method in (value_iteration, policy_iteration):
            self.assertEqual(method(P, gamma=.1)[1]["two"], "stop")
    def test_fail_closed(self):
        with self.assertRaises(RuntimeError):
            value_iteration(CYCLIC, limit=1)
        with self.assertRaises(RuntimeError):
            policy_iteration(P, rounds=1)
        with self.assertRaises(ValueError):
            value_iteration(P, gamma=1.)
        with self.assertRaises(ValueError):
            value_iteration(P, order=["two"])
        with self.assertRaises(ValueError):
            policy_evaluation(P, {"two":"publish","one":"stop","verified":"publish"})
    def test_malformed_model(self):
        bad = {"a":{"x":[(.5,"terminal",0.)]}, "terminal":{}}
        with self.assertRaises(ValueError):
            value_iteration(bad)
    def test_terminal_and_tie(self):
        model = {"s":{"first":[(1.,"t",0.)], "second":[(1.,"t",0.)]}, "t":{}}
        v, pi, _, _ = policy_iteration(model)
        self.assertEqual(pi, {"s":"first"})
        self.assertEqual(v["t"], 0.)

def report():
    outputs = {}
    for label, fn in [
        ("PI", lambda: policy_iteration(P)),
        ("VI_sync", lambda: value_iteration(P)),
        ("VI_reverse_in_place", lambda: value_iteration(P, order=["verified","one","two"]))]:
        v, pi, work, hist = fn()
        outputs[label] = {"values": v, "policy": pi, "work": vars(work),
                          "residual": residual(P, v, GAMMA),
                          "start_value_trace": [row["two"] for row in hist],
                          "expected_metrics": evaluate(pi, GAMMA)}
    for label, fn in [("VI_cycle", value_iteration),("PI_cycle", policy_iteration)]:
        v, pi, work, _ = fn(CYCLIC)
        outputs[label] = {"value":v["loop"], "policy":pi,"work":vars(work),
                          "residual":residual(CYCLIC,v,GAMMA)}
    return {"gamma":GAMMA, "residual_tolerance":TOL,
            "metric_order":["discounted_return","verified_success_probability","expected_searches"],
            "results":outputs}

if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DPTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(json.dumps(report(), indent=2))
