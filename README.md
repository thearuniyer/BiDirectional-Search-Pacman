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
| tinyMaze | 15 | 15 | 15 | 14 | **12** | **12** |
| smallMaze | 92 | 59 | 92 | 53 | 50 | **39** |
| mediumMaze | 269 | 146 | 269 | 221 | 184 | **183** |
| bigMaze | 620 | 390 | 620 | **549** | 605 | 605 |
| contoursMaze | 170 | 85 | 170 | 49 | 90 | **41** |
| openMaze | 682 | 576 | 682 | 535 | 443 | **441** |
| mediumScaryMaze | 279 | 96 | 279 | **238** | 252 | 252 |
| testMaze | **7** | 7 | **7** | **7** | **7** | **7** |
| openClassic | 63 | 141 | 63 | 27 | 27 | **21** |
| smallClassic | 38 | 8 | 38 | **8** | 14 | **8** |
| mediumClassic | 69 | 16 | 69 | **15** | 23 | **15** |
| originalClassic | 58 | 13 | 58 | **13** | 34 | **13** |
| contestClassic | 81 | 23 | 81 | 35 | 43 | **34** |
| capsuleClassic | 24 | 7 | 24 | **7** | 17 | **7** |
| powerClassic | 39 | 8 | 39 | **8** | 15 | **8** |
| trickyClassic | 60 | 32 | 60 | **15** | 22 | **15** |
| trappedClassic | 7 | 5 | 7 | **5** | 8 | **5** |
| minimaxClassic | 8 | 3 | 8 | **3** | 4 | **3** |
| testClassic | **0** | 0 | **0** | **0** | **0** | **0** |

What the numbers show:

- Bidirectional search expands fewer nodes than BFS on 16 of the 19 layouts, the same number on 2, and one more on `trappedClassic` (8 against 7). This matches the claim in the paper.
- Adding the Manhattan heuristic helps both families. BDS + Manhattan has the lowest count, or ties for it, on 17 of 19 layouts. A* + Manhattan manages 12.
- BDS + Manhattan is ahead of A* + Manhattan on `contoursMaze` (41 against 49), `openMaze` (441 against 535) and `smallMaze`. A* + Manhattan is ahead on `bigMaze` and `mediumScaryMaze`.
- DFS often expands the fewest nodes, but its path is not the shortest one, so it is left out of the comparison.

**Speed.** On the shipped layouts every algorithm finishes in a few milliseconds. On larger generated grids with 20% walls, the heap-based bidirectional search takes 0.008 s on an 80 x 80 grid (0.089 s before) and 0.026 s on 120 x 120 (0.503 s before).

## Tests

```bash
python -m unittest discover -s tests -v     # about 2 seconds
cd search && python autograder.py           # the original CS188 autograder, 26/25 on Python 3
```

The tests check that every algorithm returns a legal path of the right length on all 19 layouts, that bidirectional search does the same on 150 random mazes (with and without the Manhattan heuristic), that the numbers in `results/benchmark.csv` are reproduced exactly, and that each algorithm runs through `pacman.py`.

## Notes on the bidirectional search

`bidirectionalSearch` in `search/search.py` is an implementation of Meet in the Middle (MM). Earlier versions of it returned a path that walks into a wall on several layouts, and a path that was longer than needed on one. The causes were:

- After the first meeting point was found, the stored path was overwritten even when a later one was worse.
- The loop reused `actions_taken` while it walked the successors, so the action list of later successors could be wrong.
- Tie-breaking returned the last tied node instead of the one with the lowest g.
- A node was removed from a list while the same list was being looped over.
- When Pac-Man starts on the food, or the food cannot be reached, the search did not stop correctly.

The function was rewritten with a heap for each open list and dictionaries for g values and parents, so each node costs O(log n) instead of a scan of the whole open list.

Limits to be aware of:

- It needs a `PositionSearchProblem` (a single known goal in `problem.goal`) in which every step costs 1 and every move can be undone.
- States must be hashable.
- The heuristic is called as `heuristic(state, problem, search_type)`, where `search_type` is the start state for the forward search and the goal for the backward search. It must be consistent; Manhattan distance is.
- Because of the rewrite, node counts differ slightly from the numbers in the PDF report, which came from the earlier version.

## What is in this repository

| Path | Contents |
|---|---|
| `search/search.py` | BFS, DFS, UCS, A* and `bidirectionalSearch` |
| `search/searchAgents.py` | `SearchAgent`, `PositionSearchProblem`, `manhattanHeuristicBDS` |
| `search/benchmark.py` | Runs every algorithm on every layout and writes the CSV |
| `search/layouts/` | The maze layouts |
| `tests/` | Unit tests |
| `results/benchmark.csv` | Benchmark output |
| `docs/` | The website (served by GitHub Pages) and the GIF above |

The rest of `search/` (game engine, graphics, autograder, test cases) is the Berkeley CS188 starter code.

## Credits

Project by Juan Ortiz, Edward Meza, Juan Luna and Arun Shankar.

The Pacman game, the starter code and the autograder come from the [UC Berkeley CS188 Pacman AI projects](http://ai.berkeley.edu), created by John DeNero and Dan Klein, with student-side autograding by Brad Miller, Nick Hay and Pieter Abbeel.
Those files keep their original licensing notice.
