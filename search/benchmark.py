"""
benchmark.py
------------
Runs every search algorithm on every maze layout and records how many nodes
were expanded and what the path cost was. It uses the same code path as
`python pacman.py -l <maze> -p SearchAgent -a fn=<algorithm>`, but without any
graphics, so it finishes in a few seconds.

Usage (run from anywhere):

    python search/benchmark.py                      # print CSV to the terminal
    python search/benchmark.py --out results/benchmark.csv

A path cost of 999999 means the algorithm returned a path that is not legal
(it walks into a wall) or returned no path at all.
"""
import argparse
import csv
import os
import sys

CALLER_CWD = os.getcwd()
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)  # layout.py looks for layouts/ relative to the working directory
sys.path.insert(0, HERE)

import layout as layout_module  # noqa: E402
import pacman  # noqa: E402
import search  # noqa: E402
import searchAgents  # noqa: E402

ILLEGAL = 999999

# Same order as the original output.csv, so the files can be compared line by line.
LAYOUTS = [
    "contestClassic", "mediumMaze", "openClassic", "smallMaze", "bigMaze",
    "contoursMaze", "openMaze", "tinyMaze", "mediumScaryMaze", "mediumClassic",
    "originalClassic", "testClassic", "minimaxClassic", "powerClassic",
    "testMaze", "trappedClassic", "capsuleClassic", "smallClassic",
    "trickyClassic",
]

# name -> (search function, heuristic or None)
ALGORITHMS = {
    "bfs": (search.breadthFirstSearch, None),
    "dfs": (search.depthFirstSearch, None),
    "astar": (search.aStarSearch, None),
    "bds": (search.bidirectionalSearch, None),
    "astar_manhattan": (search.aStarSearch, searchAgents.manhattanHeuristic),
    "bds_manhattan": (search.bidirectionalSearch, searchAgents.manhattanHeuristicBDS),
}
ORIGINAL_FOUR = ["bfs", "dfs", "astar", "bds"]


def make_problem(layout_name):
    """The same problem the SearchAgent builds: reach the food at (1, 1)."""
    lay = layout_module.getLayout(layout_name)
    state = pacman.GameState()
    state.initialize(lay, 0)
    return searchAgents.PositionSearchProblem(state, warn=False, visualize=False)


def run(layout_name, algorithm):
    """Returns (actions or None, nodes expanded, path cost)."""
    fn, heuristic = ALGORITHMS[algorithm]
    problem = make_problem(layout_name)
    try:
        actions = fn(problem) if heuristic is None else fn(problem, heuristic=heuristic)
    except SystemExit:  # util.raiseNotDefined() is what the starter code calls when no path exists
        actions = None
    cost = problem.getCostOfActions(actions) if actions is not None else ILLEGAL
    return actions, problem._expanded, cost


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="write the CSV to this file instead of the terminal")
    parser.add_argument("--original", action="store_true",
                        help="only bfs, dfs, astar and bds (the columns of the original output.csv)")
    args = parser.parse_args()

    names = ORIGINAL_FOUR if args.original else list(ALGORITHMS)
    rows = []
    for lay in LAYOUTS:
        for alg in names:
            _, nodes, cost = run(lay, alg)
            rows.append([lay, alg, nodes, cost])

    if args.out:
        out = os.path.abspath(os.path.join(CALLER_CWD, args.out))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        handle = open(out, "w", newline="")
    else:
        handle = sys.stdout
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(["Layout", "Algorithm", "Nodes_Expanded", "Path_Cost"])
    writer.writerows(rows)
    if args.out:
        handle.close()
        print("wrote %d rows to %s" % (len(rows), out))


if __name__ == "__main__":
    main()
