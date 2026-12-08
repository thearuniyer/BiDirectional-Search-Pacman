# Bi-Directional Search in the Pacman Domain

Bidirectional search ("Meet in the Middle") compared with BFS, DFS and A* on the Pacman maze layouts.
Two searches run at once, one from Pac-Man and one from the food, and stop near the middle of the path.

**[Try it in your browser](https://thearuniyer.github.io/BiDirectional-Search-Pacman/)** to watch the algorithms race on any maze, or draw your own.

![BFS and bidirectional search on mediumMaze: BFS searches 269 cells, bidirectional search 184, both find the 68-step path](docs/bfs-vs-bidirectional.gif)

Read the full write-up in [Implementation and Analysis of Bi-Directional Search in the Pacman Domain.pdf](Implementation%20and%20Analysis%20of%20Bi-Directional%20Search%20in%20the%20Pacman%20Domain.pdf).
It follows Holte, Felner, Sharon, Sturtevant and Chen, *MM: A bidirectional search algorithm that is guaranteed to meet in the middle* (2016).

## Quick start

You need Python 3 (tested with 3.13). The graphical window also needs Tkinter, which ships with most Python installers.
Text mode (`-q`) needs nothing extra.

```bash
git clone https://github.com/thearuniyer/BiDirectional-Search-Pacman.git
cd BiDirectional-Search-Pacman

# Optional: create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

cd search

# Watch Pac-Man follow a path found by bidirectional search
python pacman.py -l mediumMaze -p SearchAgent -a fn=bds

# Same without graphics: prints the score and win rate only
python pacman.py -l mediumMaze -p SearchAgent -a fn=bds -q
```

Pick the maze with `-l` (for example `tinyMaze`, `smallMaze`, `mediumMaze`, `bigMaze`, `openMaze`) and the algorithm with `fn=`:

| `fn=` | Algorithm |
|---|---|
| `bfs` | Breadth-first search |
| `dfs` | Depth-first search |
| `ucs` | Uniform-cost search |
| `astar` | A* (no heuristic unless you add one) |
| `bds` | Bidirectional search (Meet in the Middle) |

Add a heuristic with `-a fn=astar,heuristic=manhattanHeuristic` or `-a fn=bds,heuristic=manhattanHeuristicBDS`.

## Results

Nodes expanded on every layout, with Pac-Man searching for the food at (1, 1). The lowest count among the algorithms that returned a shortest path is in bold. DFS is not eligible for bold, because it does not look for the shortest path.
Reproduce the table with `python search/benchmark.py`; the raw numbers are in [`results/benchmark.csv`](results/benchmark.csv).

| Layout | BFS | DFS | A* | A* + Manhattan | BDS | BDS + Manhattan |
|---|---:|---:|---:|---:|---:|---:|
| tinyMaze | 15 | 15 | 15 | 14 | **11** | 12 |
| smallMaze | 92 | 59 | 92 | 53 | 49 | **42** |
| mediumMaze | 269 | 146 | 269 | 221 | 184 | **183** |
| bigMaze | 620 | 390 | 620 | **549** | 605 | 605 |
| contoursMaze | 170 | 85 | 170 | **49** | 84 | 27 ✗ |
| openMaze | 682 | 576 | 682 | **535** | 443 ✗ | 245 ✗ |
| mediumScaryMaze | 279 | 96 | 279 | **238** | 252 | 252 † |
| testMaze | **7** | 7 | **7** | **7** | **7** | **7** |
| openClassic | 63 | 141 | 63 | 27 | 27 ✗ | **17** |
| smallClassic | 38 | 8 | 38 | **8** | 13 | **8** |
| mediumClassic | 69 | 16 | 69 | **15** | 21 | **15** |
| originalClassic | 58 | 13 | 58 | **13** | 34 | **13** |
| contestClassic | 81 | 23 | 81 | **35** | 42 | 34 ✗ |
| capsuleClassic | 24 | 7 | 24 | **7** | 14 | **7** |
| powerClassic | 39 | 8 | 39 | **8** | 14 | **8** |
| trickyClassic | 60 | 32 | 60 | **15** | 21 | **15** |
| trappedClassic | 7 | 5 | 7 | **5** | 8 | 7 |
| minimaxClassic | 8 | 3 | 8 | **3** | **3** | **3** |
| testClassic | **0** | 0 | **0** | **0** | 2 ✗ | 2 ✗ |

✗ the algorithm returned a path that walks into a wall (path cost 999999 in the CSV). † the path is legal but longer than the shortest one.

Bidirectional search expands fewer nodes than BFS on most mazes, which matches the claim in the paper.
With the Manhattan heuristic, A* is often the best choice on open mazes, as the report also finds.

## Tests

```bash
python -m unittest discover -s tests -v     # about 2 seconds
cd search && python autograder.py           # the original CS188 autograder, 26/25 on Python 3
```

The tests check that every algorithm returns a legal path of the right length on all 19 layouts, that the numbers in `results/benchmark.csv` are reproduced exactly, and that each algorithm runs through `pacman.py`.

## Known issues

The bidirectional search in `search/search.py` does not return a correct path on a few layouts:

| Variant | Layouts where it fails |
|---|---|
| `bds` | openClassic, openMaze, testClassic |
| `bds` + `manhattanHeuristicBDS` | contestClassic, contoursMaze, openMaze, mediumScaryMaze, testClassic |

The causes, all in `bidirectionalSearch`:

- After the first meeting point is found, the stored path is overwritten even when a later one is worse.
- The loop reuses `actions_taken` while it walks the successors, so the prefix of later successors can be wrong.
- Tie-breaking in `getNode` assigns `ming = node` instead of `ming = node[3]`, so it always returns the last tied node.
  This is kept on purpose, so that the Python 3 port gives the same numbers as the original Python 2 code.
- `removeState` changes a list while looping over it.

`tests/test_search_algorithms.py` lists these layouts, and fails when one of them starts working so the list can be updated.
The [website](https://thearuniyer.github.io/BiDirectional-Search-Pacman/) uses a corrected implementation, so its bidirectional numbers differ slightly from the table above.

## What is in this repository

| Path | Contents |
|---|---|
| `search/pacman.py` | Main entry point for running Pac-Man games |
| `search/search.py` | BFS, DFS, UCS, A* and `bidirectionalSearch` |
| `search/searchAgents.py` | `SearchAgent`, `PositionSearchProblem`, `getCostOfActionsBackward`, `manhattanHeuristicBDS` |
| `search/benchmark.py` | Runs every algorithm on every layout and writes the CSV |
| `search/autograder.py` | Runs the CS188 search autograder against `search/test_cases/` |
| `search/layouts/` | Maze layout files (`.lay`) |
| `search/test_cases/` | CS188 autograder test cases (`q1`–`q8`) |
| `tests/test_search_algorithms.py` | Unit tests verifying path legality, lengths, and benchmark reproduction |
| `results/benchmark.csv` | Benchmark output (nodes expanded and path costs) |
| `docs/index.html` | Interactive browser visualization (served by GitHub Pages) |
| `docs/bfs-vs-bidirectional.gif` | Animated comparison of BFS vs. bidirectional search on `mediumMaze` |
| `Implementation and Analysis of Bi-Directional Search in the Pacman Domain.pdf` | Full project write-up and analysis |

The rest of `search/` (game engine, graphics, autograder, test cases) is the Berkeley CS188 starter code.

## Credits

Project by Juan Ortiz, Edward Meza, Juan Luna and Arun Shankar.

The Pacman game, the starter code and the autograder come from the [UC Berkeley CS188 Pacman AI projects](http://ai.berkeley.edu), created by John DeNero and Dan Klein, with student-side autograding by Brad Miller, Nick Hay and Pieter Abbeel.
Those files keep their original licensing notice.
