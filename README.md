# Bi-Directional Search in the Pacman Domain

This project implements and analyzes various search algorithms, including a Meet in the Middle (Bidirectional Search, BDS) algorithm, within the Pacman domain for pathfinding problems.

## Team Members

- Juan Ortiz
- Edward Meza
- Juan Luna
- Arun Shankar

## Requirements

- **Python 2.7** (required for compatibility with the provided codebase)

## Project Structure

All main code is located in the [`search`](search) directory:

- [`pacman.py`](search/pacman.py): Main entry point for running Pacman games.
- [`search.py`](search/search.py): Implements generic search algorithms (BFS, DFS, UCS, A*, BDS).
- [`searchAgents.py`](search/searchAgents.py): Defines various Pacman agents and search problems.
- [`game.py`](search/game.py): Core game logic and data structures.
- [`graphicsDisplay.py`](search/graphicsDisplay.py), [`graphicsUtils.py`](search/graphicsUtils.py): Visualization utilities.
- [`layouts.txt`](search/layouts.txt): Maze layouts for testing.
- [`autograder.py`](search/autograder.py), [`searchTestClasses.py`](search/searchTestClasses.py): Autograding and test infrastructure.
- Additional files for agents, grading, and utilities.

## Running the Project

To run a pathfinding problem, use:

```sh
python [pacman.py](http://_vscodecontentref_/0) -l <maze> -p SearchAgent -a fn=<algorithm>
```

Where maze can be: smallMaze, mediumMaze, bigMaze

Different algorithms can be used:
bfs - Breadth First Search
dfs - Depth First Search
astar - A* Search
ucs - Uniform Cost Search
bds - Bidirectional Search

For example to run the path finding problem on the mediumMaze using bidirectional search do the following:

python pacman.py -l mediumMaze -p SearchAgent -a fn=bds
