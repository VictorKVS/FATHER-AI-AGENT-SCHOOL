"""FTR-EDU-SRC-B03-CH03 / MDP-00. Synthetic analytical reference, not LLM training.

Inputs: finite known transitions; gamma in [0,1).
Outputs: action values, optimal policy, exact trajectory expectations.
Source: Sutton & Barto (2018), chapter 3; backward induction (chapter 4 preview).
Safety: only explicitly allowed actions; terminal states have no actions.
No external packages, network, personal data or model calls.
"""
from functools import lru_cache
import json
import math
import unittest

# (probability, next state, reward); search can succeed, or exhaust attempts.
# "stop" means a truthful incomplete result, never unauthorized publication.
P = {
    "two": {"stop": [(1., "incomplete", 0.)],
            "search": [(0.6, "verified", -1.), (0.4, "one", -1.)]},
    "one": {"stop": [(1., "incomplete", 0.)],
            "search": [(0.6, "verified", -1.), (0.4, "incomplete", -1.)]},
    "verified": {"stop": [(1., "incomplete", 0.)],
                 "publish": [(1., "success", 10.)]},
    "success": {}, "incomplete": {},
}
def solve(gamma):
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0,1)")
    @lru_cache(None)
    def value(s):
        return max((q(s, a) for a in P[s]), default=0.)
    def q(s, a):
        return sum(p * (r + gamma * value(nxt)) for p, nxt, r in P[s][a])
    return {s: {a: q(s, a) for a in P[s]} for s in P}

def choose(q):
    # deterministic tie-break: keep first action in insertion order (stop first).
    return {s: max(actions, key=actions.get) for s, actions in q.items() if actions}

def evaluate(policy, gamma, state="two"):
    if not P[state]:
        return 0., float(state == "success"), 0.
    a = policy[state]
    if a not in P[state]:
        raise ValueError("prohibited action")
    g = success = calls = 0.
    for p, nxt, r in P[state][a]:
        ng, ns, nc = evaluate(policy, gamma, nxt)
        g += p * (r + gamma * ng)
        success += p * ns
        calls += p * (int(a == "search") + nc)
    return g, success, calls

class ContractTests(unittest.TestCase):
    def test_probabilities(self):
        for actions in P.values():
            for outcomes in actions.values():
                self.assertTrue(all(0 <= p <= 1 and nxt in P for p, nxt, _ in outcomes))
                self.assertAlmostEqual(sum(p for p, _, _ in outcomes), 1.)
    def test_terminal(self):
        q = solve(.9)
        self.assertEqual(q["success"], {})
        self.assertEqual(q["incomplete"], {})
    def test_bellman(self):
        q = solve(.9)
        self.assertAlmostEqual(q["one"]["search"], 4.4)
        self.assertAlmostEqual(q["two"]["search"], 5.984)
        self.assertAlmostEqual(q["verified"]["publish"], 10.)
    def test_exact_metrics(self):
        val, success, calls = evaluate(choose(solve(.9)), .9)
        self.assertAlmostEqual(val, 5.984)
        self.assertAlmostEqual(success, .84)
        self.assertAlmostEqual(calls, 1.4)
    def test_discount(self):
        self.assertEqual(choose(solve(.1))["two"], "stop")
        self.assertEqual(choose(solve(0.))["two"], "stop")
        with self.assertRaises(ValueError):
            solve(1.)
    def test_denial(self):
        self.assertNotIn("publish", P["two"])
        self.assertNotIn("publish", P["one"])
        with self.assertRaises(ValueError):
            evaluate({"two": "publish"}, .9)
    def test_baselines(self):
        fixed = {"two":"search", "one":"stop", "verified":"publish"}
        g, p, n = evaluate(fixed, .9)
        self.assertAlmostEqual(g, 4.4)
        self.assertAlmostEqual(p, .6)
        self.assertAlmostEqual(n, 1.)
        self.assertEqual(evaluate({"two":"stop"}, .9), (0.,0.,0.))

if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    q = solve(.9)
    print(json.dumps({"gamma": .9, "metric_order":["discounted_return", "verified_success_probability", "expected_searches"],
        "q": q, "optimal_policy": choose(q),
        "optimal": evaluate(choose(q), .9),
        "one_search": evaluate({"two":"search","one":"stop","verified":"publish"}, .9),
        "greedy_stop": evaluate({"two":"stop"}, .9),
        "low_gamma_policy":choose(solve(.1))}, indent=2))
