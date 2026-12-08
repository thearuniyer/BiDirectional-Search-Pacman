"""
Tests for the search algorithms.

Run from the repository root with:

    python -m unittest discover -s tests -v

What is checked
---------------
* BFS, A* and A* with the Manhattan heuristic return a legal path of the best possible
  length on every maze layout. DFS returns a legal path.
* Bidirectional search (BDS) is checked layout by layout. It currently returns a wrong
  path on a few layouts; those are listed in KNOWN_BDS_FAILURES. Two tests guard the list:
  one requires BDS to be correct everywhere else, the other fails as soon as a listed
  layout starts working, so the list never goes stale. After fixing BDS, empty the list.
* The numbers in results/benchmark.csv are reproduced exactly.
* Every algorithm can be run through pacman.py in text mode.
"""
import csv
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEARCH_DIR = os.path.join(ROOT, "search")
sys.path.insert(0, SEARCH_DIR)
os.chdir(SEARCH_DIR)  # layout.py loads layouts/ relative to the working directory

import benchmark  # noqa: E402
import util  # noqa: E402
from game import Actions  # noqa: E402

LAYOUTS = benchmark.LAYOUTS

# Layouts where the repository's bidirectional search does not return a legal, shortest path.
# See "Known issues" in the README.
KNOWN_BDS_FAILURES = {
    "bds": {"openClassic", "openMaze", "testClassic"},
    "bds_manhattan": {"contestClassic", "contoursMaze", "openMaze", "mediumScaryMaze", "testClassic"},
}


def is_legal(layout_name, actions):
    """True if the actions never walk into a wall and end on the food."""
    if actions is None:
        return False
    problem = benchmark.make_problem(layout_name)
    x, y = problem.getStartState()
    for action in actions:
        dx, dy = Actions.directionToVector(action)
        x, y = int(x + dx), int(y + dy)
        if problem.walls[x][y]:
            return False
    return (x, y) == problem.goal


def shortest_length(layout_name):
    return len(benchmark.run(layout_name, "bfs")[0])


class ClassicAlgorithms(unittest.TestCase):
    def test_optimal_algorithms_find_a_shortest_path(self):
        for algorithm in ("bfs", "astar", "astar_manhattan"):
            for layout_name in LAYOUTS:
                with self.subTest(algorithm=algorithm, layout=layout_name):
                    actions, _, cost = benchmark.run(layout_name, algorithm)
                    self.assertTrue(is_legal(layout_name, actions), "path is not legal")
                    self.assertEqual(len(actions), shortest_length(layout_name))
                    self.assertEqual(cost, len(actions))

    def test_dfs_finds_a_legal_path(self):
        for layout_name in LAYOUTS:
            with self.subTest(layout=layout_name):
                actions, _, _ = benchmark.run(layout_name, "dfs")
                self.assertTrue(is_legal(layout_name, actions))

    def test_manhattan_heuristic_never_expands_more_than_bfs_on_open_mazes(self):
        for layout_name in ("openMaze", "contoursMaze", "mediumMaze"):
            with self.subTest(layout=layout_name):
                bfs_nodes = benchmark.run(layout_name, "bfs")[1]
                astar_nodes = benchmark.run(layout_name, "astar_manhattan")[1]
                self.assertLessEqual(astar_nodes, bfs_nodes)


class BidirectionalSearch(unittest.TestCase):
    def check(self, algorithm, layout_name):
        actions, _, _ = benchmark.run(layout_name, algorithm)
        return is_legal(layout_name, actions) and len(actions) == shortest_length(layout_name)

    def test_correct_on_every_layout_that_is_not_a_known_failure(self):
        for algorithm, known in KNOWN_BDS_FAILURES.items():
            for layout_name in LAYOUTS:
                if layout_name in known:
                    continue
                with self.subTest(algorithm=algorithm, layout=layout_name):
                    self.assertTrue(self.check(algorithm, layout_name),
                                    "BDS stopped returning a shortest legal path here")

    def test_known_failures_are_still_failing(self):
        """Fails when a bug is fixed, as a reminder to shrink KNOWN_BDS_FAILURES."""
        for algorithm, known in KNOWN_BDS_FAILURES.items():
            for layout_name in sorted(known):
                with self.subTest(algorithm=algorithm, layout=layout_name):
                    self.assertFalse(self.check(algorithm, layout_name),
                                     "now correct: remove it from KNOWN_BDS_FAILURES")


class Benchmark(unittest.TestCase):
    def test_results_file_is_reproduced_exactly(self):
        path = os.path.join(ROOT, "results", "benchmark.csv")
        with open(path, newline="") as handle:
            recorded = [(r["Layout"], r["Algorithm"], int(r["Nodes_Expanded"]), int(r["Path_Cost"]))
                        for r in csv.DictReader(handle)]
        self.assertEqual(len(recorded), len(LAYOUTS) * len(benchmark.ALGORITHMS))
        for layout_name, algorithm, nodes, cost in recorded:
            with self.subTest(layout=layout_name, algorithm=algorithm):
                _, got_nodes, got_cost = benchmark.run(layout_name, algorithm)
                self.assertEqual((got_nodes, got_cost), (nodes, cost))


class CommandLine(unittest.TestCase):
    def test_every_algorithm_runs_through_pacman_py(self):
        for algorithm in ("bfs", "dfs", "ucs", "astar", "bds"):
            with self.subTest(algorithm=algorithm):
                result = subprocess.run(
                    [sys.executable, "pacman.py", "-l", "mediumMaze", "-p", "SearchAgent",
                     "-a", "fn=" + algorithm, "-q", "--frameTime", "0"],
                    cwd=SEARCH_DIR, capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr[-500:])
                self.assertIn("Win Rate:      1/1", result.stdout)


class DataStructures(unittest.TestCase):
    def test_priority_queue_update_keeps_the_cheaper_entry(self):
        queue = util.PriorityQueue()
        queue.push("a", 5)
        queue.push("b", 3)
        queue.update("a", 1)  # cheaper: replaces
        queue.update("b", 9)  # more expensive: ignored
        self.assertEqual([queue.pop(), queue.pop()], ["a", "b"])
        self.assertTrue(queue.isEmpty())

    def test_queue_is_fifo_and_stack_is_lifo(self):
        queue, stack = util.Queue(), util.Stack()
        for item in (1, 2, 3):
            queue.push(item)
            stack.push(item)
        self.assertEqual([queue.pop() for _ in range(3)], [1, 2, 3])
        self.assertEqual([stack.pop() for _ in range(3)], [3, 2, 1])


if __name__ == "__main__":
    unittest.main()
