"""
Tests for the search algorithms.

Run from the repository root with:

    python -m unittest discover -s tests -v

What is checked
---------------
* BFS, A* and A* with the Manhattan heuristic return a legal path of the best possible
  length on every maze layout. DFS returns a legal path.
* Bidirectional search (BDS), with and without the Manhattan heuristic, returns a legal
  shortest path on every layout and on 150 randomly generated mazes. The edge cases
  "start is the goal" and "goal cannot be reached" behave like the other algorithms.
* The numbers in results/benchmark.csv are reproduced exactly.
* Every algorithm can be run through pacman.py in text mode.
"""
import csv
import os
import random
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEARCH_DIR = os.path.join(ROOT, "search")
sys.path.insert(0, SEARCH_DIR)
os.chdir(SEARCH_DIR)  # layout.py loads layouts/ relative to the working directory

import benchmark  # noqa: E402
import layout as layout_module  # noqa: E402
import pacman  # noqa: E402
import search  # noqa: E402
import searchAgents  # noqa: E402
import util  # noqa: E402
from game import Actions  # noqa: E402

LAYOUTS = benchmark.LAYOUTS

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


def random_problem(seed):
    """A random maze with Pac-Man and the food on random open cells."""
    rnd = random.Random(seed)
    width, height = rnd.randint(6, 16), rnd.randint(6, 12)
    grid = [["%" if x in (0, width - 1) or y in (0, height - 1) or rnd.random() < 0.3 else " "
             for x in range(width)] for y in range(height)]
    open_cells = [(x, row) for row in range(height) for x in range(width) if grid[row][x] == " "]
    (start_x, start_row), (goal_x, goal_row) = rnd.choice(open_cells), rnd.choice(open_cells)
    grid[start_row][start_x] = "P"
    lines = ["".join(row) for row in grid]
    # the first line of a layout is the top row, but y counts from the bottom in the game
    return layout_module.Layout(lines), (start_x, height - 1 - start_row), (goal_x, height - 1 - goal_row)


def problem_for(lay, goal):
    state = pacman.GameState()
    state.initialize(lay, 0)
    return searchAgents.PositionSearchProblem(state, goal=goal, warn=False, visualize=False)


def legal_and_ends_on_goal(problem, actions):
    x, y = problem.getStartState()
    for action in actions:
        dx, dy = Actions.directionToVector(action)
        x, y = int(x + dx), int(y + dy)
        if problem.walls[x][y]:
            return False
    return (x, y) == problem.goal


class BidirectionalSearch(unittest.TestCase):
    def test_shortest_legal_path_on_every_layout(self):
        for algorithm in ("bds", "bds_manhattan"):
            for layout_name in LAYOUTS:
                with self.subTest(algorithm=algorithm, layout=layout_name):
                    actions, _, cost = benchmark.run(layout_name, algorithm)
                    self.assertTrue(is_legal(layout_name, actions), "path is not legal")
                    self.assertEqual(len(actions), shortest_length(layout_name))
                    self.assertEqual(cost, len(actions))

    def test_shortest_legal_path_on_random_mazes(self):
        heuristics = {"bds": search.nullHeuristic, "bds_manhattan": searchAgents.manhattanHeuristicBDS}
        solvable = 0
        for seed in range(150):
            lay, start, goal = random_problem(seed)
            try:
                shortest = len(search.breadthFirstSearch(problem_for(lay, goal)))
            except SystemExit:  # the food cannot be reached: BDS has to give up the same way
                for name, heuristic in heuristics.items():
                    with self.subTest(seed=seed, algorithm=name), self.assertRaises(SystemExit):
                        search.bidirectionalSearch(problem_for(lay, goal), heuristic=heuristic)
                continue
            solvable += 1
            for name, heuristic in heuristics.items():
                with self.subTest(seed=seed, algorithm=name):
                    problem = problem_for(lay, goal)
                    actions = search.bidirectionalSearch(problem, heuristic=heuristic)
                    self.assertTrue(legal_and_ends_on_goal(problem, actions), "path is not legal")
                    self.assertEqual(len(actions), shortest)
        self.assertGreater(solvable, 50, "the generator should produce many solvable mazes")

    def test_pacman_already_on_the_food(self):
        lay = layout_module.Layout(["%%%%%", "%P  %", "%%%%%"])
        self.assertEqual(search.bidirectionalSearch(problem_for(lay, (1, 1))), [])

    def test_food_inside_a_wall_ends_the_search(self):
        lay = layout_module.Layout(["%%%%%", "%P %%", "%%%%%"])
        with self.assertRaises(SystemExit):
            search.bidirectionalSearch(problem_for(lay, (3, 1)))

    def test_unreachable_food_ends_the_search_like_bfs(self):
        lay = layout_module.Layout(["%%%%%%%", "%P%   %", "%%%%%%%"])
        with self.assertRaises(SystemExit):
            search.breadthFirstSearch(problem_for(lay, (4, 1)))
        with self.assertRaises(SystemExit):
            search.bidirectionalSearch(problem_for(lay, (4, 1)))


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
