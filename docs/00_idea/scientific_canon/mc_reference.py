"""FTR-EDU-SRC-B03-CH05 / MC-00: sample-based episodic RL on MDP-00.
Inputs: allowed action sets, sample episodes, gamma, recorded behavior probabilities.
Outputs: first/every-visit means, epsilon-soft control, OIS/WIS/PDIS, ESS.
P is used ONLY by the simulator and exact audit; learners cannot query transition
probabilities. No LLM, real tools, user data or network. Sutton & Barto 2018 ch. 5.
"""
from collections import defaultdict
from dataclasses import dataclass
import json
import math
import random
import statistics
import unittest
from mdp_reference import P, evaluate, solve, choose

GAMMA = .9
A = {s: tuple(a) for s, a in P.items() if a}
TARGET = {"two": "search", "one": "search", "verified": "publish"}
EXACT = 5.984

@dataclass(frozen=True)
class Step:
    state: str
    action: str
    reward: float
    propensity: float
    next_state: str

def deterministic(policy):
    def distribution(s):
        return {a: float(a == policy[s]) for a in A[s]}
    return distribution

def uniform(s):
    return {a: 1 / len(A[s]) for a in A[s]}

def greedy(q):
    # deterministic tie-break: STOP first, except for strictly higher value
    return {s: max(actions, key=lambda a: q.get((s, a), 0.)) for s, actions in A.items()}

def epsilon_soft(q, epsilon):
    if not 0 < epsilon <= 1:
        raise ValueError("epsilon must be in (0,1]")
    best = greedy(q)
    return lambda s: {a: epsilon/len(A[s]) + (1-epsilon)*int(a == best[s]) for a in A[s]}

def episode(rng, distribution, start="two", limit=3):
    s = start
    trace = []
    for _ in range(limit):
        if s not in A:
            return trace
        dist = distribution(s)
        if set(dist) != set(A[s]) or not all(math.isfinite(x) and 0 <= x <= 1 for x in dist.values()) or not math.isclose(sum(dist.values()), 1.):
            raise ValueError("invalid or prohibited policy")
        a = rng.choices(list(dist), weights=list(dist.values()), k=1)[0]
        events = P[s][a]  # simulator only
        _, nxt, reward = rng.choices(events, weights=[p for p, _, _ in events], k=1)[0]
        trace.append(Step(s, a, reward, dist[a], nxt))
        s = nxt
    if s in A:
        raise RuntimeError("episode truncated: do not treat as natural termination")
    return trace

def returns(trace, gamma=GAMMA):
    if not 0 <= gamma <= 1:
        raise ValueError("invalid gamma")
    out = [0.] * len(trace)
    g = 0.
    for i in range(len(trace)-1, -1, -1):
        g = trace[i].reward + gamma*g
        out[i] = g
    return out

class Mean:
    def __init__(self):
        self.n = defaultdict(int)
        self.v = defaultdict(float)
    def update(self, key, value):
        self.n[key] += 1
        self.v[key] += (value-self.v[key])/self.n[key]

def learn(trace, mean, first=True, action=False):
    seen = set()
    for step, g in zip(trace, returns(trace)):
        k = (step.state, step.action) if action else step.state
        if not first or k not in seen:
            mean.update(k, g)
        seen.add(k)

def ensure_coverage(target, behavior):
    for s, actions in A.items():
        t, b = target(s), behavior(s)
        for a in actions:
            if t.get(a, 0.) > 0 and b.get(a, 0.) <= 0:
                raise ValueError("unsupported target action")

def importance(trace, target):
    """Start-state full ordinary and per-decision importance terms."""
    weight, pdis = 1., 0.
    for i, step in enumerate(trace):
        if not 0 < step.propensity <= 1:
            raise ValueError("invalid logged propensity")
        weight *= target(step.state).get(step.action, 0.) / step.propensity
        pdis += GAMMA**i * weight * step.reward
    return weight, weight * returns(trace)[0], pdis

class IS:
    def __init__(self):
        self.n = 0
        self.weight = self.weight2 = self.total = self.pdis = 0.
    def update(self, trace, target):
        w, wg, pd = importance(trace, target)
        self.n += 1
        self.weight += w
        self.weight2 += w*w
        self.total += wg
        self.pdis += pd
    def report(self):
        if not self.n:
            raise ValueError("no samples")
        return {"ois": self.total/self.n,
                "wis": self.total/self.weight if self.weight else None,
                "pdis": self.pdis/self.n,
                "ess": self.weight**2/self.weight2 if self.weight2 else 0.,
                "mean_weight": self.weight/self.n}

def sample_metrics(distribution, seed, n):
    rng = random.Random(seed)
    trace = [episode(rng, distribution) for _ in range(n)]
    return {"episodes": n, "value": statistics.fmean(returns(t)[0] for t in trace),
            "success": statistics.fmean(t[-1].next_state == "success" for t in trace),
            "searches": statistics.fmean(sum(s.action == "search" for s in t) for t in trace)}

def control(seed, n, epsilon=.2):
    rng = random.Random(seed)
    q = Mean()
    for _ in range(n):
        trace = episode(rng, epsilon_soft(q.v, epsilon))
        learn(trace, q, first=True, action=True)
    return greedy(q.v), q

def experiment():
    target = deterministic(TARGET)
    ensure_coverage(target, uniform)
    budgets = [100, 1000, 10000]
    rows = []
    for seed in range(20):
        on_rng, off_rng = random.Random(100+seed), random.Random(200+seed)
        first, every, off = Mean(), Mean(), IS()
        for i in range(1, budgets[-1]+1):
            t = episode(on_rng, target)
            learn(t, first)
            learn(t, every, first=False)
            off.update(episode(off_rng, uniform), target)
            if i in budgets:
                rows.append({"seed": seed, "n": i, "on": first.v["two"],
                             "every": every.v["two"], **off.report()})
    out = []
    for n in budgets:
        group = [r for r in rows if r["n"] == n]
        result = {"n_per_replication": n, "replications": len(group)}
        for k in ("on", "ois", "wis", "pdis"):
            values = [r[k] for r in group if r[k] is not None]
            result[k] = {"mean": statistics.fmean(values) if values else None,
                         "rmse": math.sqrt(statistics.fmean((v-EXACT)**2 for v in values)) if values else None,
                         "defined_replicates": len(values)}
        result["mean_ess"] = statistics.fmean(r["ess"] for r in group)
        result["first_every_identical"] = all(r["on"] == r["every"] for r in group)
        out.append(result)
    policy, q = control(300, 10000)
    return {"exact": EXACT, "gamma": GAMMA, "behavior": "uniform allowed actions",
            "evaluation": out, "control": {"train_episodes": 10000, "epsilon": .2,
            "seed": 300, "policy": policy, "counts": {f"{s}/{a}": n for (s,a),n in q.n.items()},
            "q": {f"{s}/{a}": v for (s,a),v in q.v.items()},
            "holdout": sample_metrics(deterministic(policy), 400, 5000),
            "exact_audit": evaluate(policy, GAMMA)},
            "on_training_episodes": 200000, "off_training_episodes": 200000,
            "control_training_episodes": 10000, "holdout_episodes": 5000,
            "model_api_calls": 0, "qualification": "NOT_PERFORMED"}

class Tests(unittest.TestCase):
    def test_exact_oracle_unchanged(self):
        self.assertEqual(choose(solve(GAMMA)), TARGET)
        self.assertAlmostEqual(evaluate(TARGET, GAMMA)[0], EXACT)
    def test_return(self):
        t = [Step("two","search",-1,.5,"one"),Step("one","search",-1,.5,"verified"),Step("verified","publish",10,.5,"success")]
        for actual, expected in zip(returns(t), (6.2,8.,10.)):
            self.assertAlmostEqual(actual, expected)
    def test_first_every_revisit(self):
        t = [Step("x","a",1,1,"x"),Step("x","a",2,1,"terminal")]
        f,e=Mean(),Mean()
        learn(t,f);learn(t,e,first=False)
        self.assertAlmostEqual(f.v["x"],2.8)
        self.assertAlmostEqual(e.v["x"],2.4)
        self.assertEqual((f.n["x"],e.n["x"]),(1,2))
    def test_on_policy_weight_one(self):
        t = episode(random.Random(4),deterministic(TARGET))
        self.assertEqual(importance(t,deterministic(TARGET))[0],1.)
    def test_off_policy_weights(self):
        t = [Step("two","search",-1,.5,"verified"),Step("verified","publish",10,.5,"success")]
        w,wg,pd=importance(t,deterministic(TARGET))
        self.assertEqual((w,wg,pd),(4.,32.,34.))
    def test_zero_weight_and_undefined_wis(self):
        i=IS()
        i.update([Step("two","stop",0,.5,"incomplete")],deterministic(TARGET))
        self.assertEqual(i.report()["ois"],0.)
        self.assertIsNone(i.report()["wis"])
        self.assertEqual(i.report()["ess"],0.)
    def test_coverage(self):
        ensure_coverage(deterministic(TARGET),uniform)
        with self.assertRaises(ValueError):
            ensure_coverage(deterministic(TARGET),deterministic({s:"stop" for s in A}))
    def test_mask(self):
        with self.assertRaises(ValueError):
            episode(random.Random(1),lambda _:{"publish":1.})
        for s in A:
            d=epsilon_soft({},.2)(s)
            self.assertEqual(set(d),set(A[s]))
            self.assertAlmostEqual(sum(d.values()),1.)
            self.assertTrue(all(v>0 for v in d.values()))
    def test_truncation(self):
        with self.assertRaises(RuntimeError):
            episode(random.Random(1),deterministic(TARGET),limit=0)
    def test_control_and_holdout(self):
        p,q=control(300,10000)
        self.assertEqual(p,TARGET)
        self.assertEqual(set(q.n),{(s,a) for s in A for a in A[s]})
        self.assertAlmostEqual(evaluate(p,GAMMA)[0],EXACT)
        self.assertEqual(sample_metrics(deterministic(p),400,10),
                         sample_metrics(deterministic(p),400,10))

if __name__ == "__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(json.dumps(experiment(),indent=2))
