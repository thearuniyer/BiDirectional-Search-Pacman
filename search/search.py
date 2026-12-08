# search.py
# ---------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


"""
In search.py, you will implement generic search algorithms which are called by
Pacman agents (in searchAgents.py).
"""

import heapq
import util

class SearchProblem:
    """
    This class outlines the structure of a search problem, but doesn't implement
    any of the methods (in object-oriented terminology: an abstract class).

    You do not need to change anything in this class, ever.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        For a given state, this should return a list of triples, (successor,
        action, stepCost), where 'successor' is a successor to the current
        state, 'action' is the action required to get there, and 'stepCost' is
        the incremental cost of expanding to that successor.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
         actions: A list of actions to take

        This method returns the total cost of a particular sequence of actions.
        The sequence must be composed of legal moves.
        """
        util.raiseNotDefined()


def tinyMazeSearch(problem):
    """
    Returns a sequence of moves that solves tinyMaze.  For any other maze, the
    sequence of moves will be incorrect, so only use this for tinyMaze.
    """
    from game import Directions
    s = Directions.SOUTH
    w = Directions.WEST
    return  [s, s, w, s, w, w, s, w]

def depthFirstSearch(problem):
    """
    Search the deepest nodes in the search tree first.

    Your search algorithm needs to return a list of actions that reaches the
    goal. Make sure to implement a graph search algorithm.

    To get started, you might want to try some of these simple commands to
    understand the search problem that is being passed in:

    print "Start:", problem.getStartState()
    print "Is the start a goal?", problem.isGoalState(problem.getStartState())
    print "Start's successors:", problem.getSuccessors(problem.getStartState())
    """
    "*** YOUR CODE HERE ***"

    # This implementation expands more nodes than the second one but it is accepted by the
    # autograder
    #print "Using DFS"

    # Set of candidate nodes to be explored
    # It will also hold the actions that were taken to get from the starting state to that state
    fringe = util.Stack()

    # List to keep track of what nodes (states) have been visited so as to not visit them again
    visited_nodes = []

    # Push in the first node along with a list of no actions
    # Since it is the starting node and no actions were taken to get to it
    # It will be popped first
    fringe.push((problem.getStartState(),[]))

    # Do this as long as the fringe is not empty
    while(fringe.isEmpty() == 0):
        # Pop the latest node and the actions taken to get to it
        working_state, actions_taken = fringe.pop()

        # As long as the state has not been visited ... 
        if(working_state not in visited_nodes):
            
            # Mark the state as visited
            visited_nodes.append(working_state)

            # If goal was found, return the actions taken to get to it
            if(problem.isGoalState(working_state)):
                return actions_taken
            
            # Add successors to the fringe
            for next_state in problem.getSuccessors(working_state):
                state, current_action, cost = next_state
                fringe.push((state,actions_taken + [current_action]))

    util.raiseNotDefined()

def breadthFirstSearch(problem):
    #Search the shallowest nodes in the search tree first.
    "*** YOUR CODE HERE ***"
    # This implementation is basically the same as the one for DFS
    # only that a queque is used instead of a stack
    #print "Using BFS"
    fringe = util.Queue()
    visited_nodes = []

    fringe.push((problem.getStartState(),[]))

    while(fringe.isEmpty() == 0):
        working_state, actions_taken = fringe.pop()

        if(working_state not in visited_nodes):
            visited_nodes.append(working_state)

            if(problem.isGoalState(working_state)):
                return actions_taken

            for next_state in problem.getSuccessors(working_state):
                state, current_action, cost = next_state
                fringe.push((state,actions_taken + [current_action]))

    util.raiseNotDefined()

def uniformCostSearch(problem):
    """Search the node of least total cost first."""
    "*** YOUR CODE HERE ***"

    #print "Using UCS"

    # Set of candidate nodes to be explored
    # It also holds actions needed to get there from the starting state
    # Priority queue is used to pop out the node with least cost
    fringe = util.PriorityQueue()

    # List of visited nodes
    visited_nodes = []

    # Push starting node and empty list of actions to queue, it has priority 0
    fringe.push( (problem.getStartState(), []),0)
    
    # Do this as long as the fringe is not empty
    while(fringe.isEmpty() == 0):
        # Pop cheapest node
        working_state, actions_taken = fringe.pop()

        # As long as node has not been added to the visited_nodes list, add it
        if(working_state not in visited_nodes):
            visited_nodes.append(working_state)
            
            # If the popped node is the solution return the actions taken to get to it
            if(problem.isGoalState(working_state)):
                #print "Actions taken to get from", problem.getStartState(), "to", state, "are", actions_taken + [current_action] #???
                return actions_taken

            # Push successors to the fringe and update it so the next node popped is the cheapest one
            for next_state in problem.getSuccessors(working_state):
                state, current_action, cost = next_state
                # If item is not in fringe, add it
                # If item is alredy in fringe but with higher priority, more cost?, update it with this one
                # If item is already in fringe but with less priority, cheaper?, do nothing
                # The predifined update utility function takes care of all these cases
                fringe.update((state, actions_taken + [current_action]), problem.getCostOfActions(actions_taken + [current_action]))

    # Implementation below "works" but does not pass autograder
    util.raiseNotDefined()

def nullHeuristic(state, problem=None, search_type=None):
    """
    A heuristic function estimates the cost from the current state to the nearest
    goal in the provided SearchProblem.  This heuristic is trivial.
    """
    return 0

def aStarSearch(problem, heuristic=nullHeuristic):
    """Search the node that has the lowest combined cost and heuristic first."""
    "*** YOUR CODE HERE ***"

    #print "Using A*"
    # This will be similar to uniform cost search
    # In this case the priority is the sum of the cost to the node + the heuristic

    fringe = util.PriorityQueue()
    visited_nodes = []

    # Push starting node to fringe 
    # It's priority is the heuristic we passed
    fringe.push( (problem.getStartState(), []), heuristic(problem.getStartState(),problem) )

    # While fringe is not empty
    while(fringe.isEmpty() == 0):
        #print("The priority is", fringe.peek_pr())
        working_state, actions_taken = fringe.pop()

        if (working_state not in visited_nodes):
            visited_nodes.append(working_state)

            if(problem.isGoalState(working_state)):
                return actions_taken

            for next_state in problem.getSuccessors(working_state):
                state, current_action, cost = next_state
                #gn = problem.getCostOfActions(actions_taken + [current_action])
                #hn = heuristic(working_state, problem)
                #print "gn =", gn,"hn =", hn
                fringe.update((state, actions_taken + [current_action]), problem.getCostOfActions(actions_taken+[current_action]) + heuristic(state,problem) )


    # This implementation is working but the autograder is not accpepting
    util.raiseNotDefined()

def bidirectionalSearch(problem, heuristic=nullHeuristic):
    """
    Bidirectional search: Meet in the Middle (MM), by Holte, Felner, Sharon,
    Sturtevant and Chen (2016).

    One search starts at Pac-Man and one at the food. Each node gets the priority
    max(f, 2g), so neither search goes beyond the middle of the shortest path. The
    search stops once no open node can lead to a path shorter than the best one found.

    Works with a PositionSearchProblem (a single known goal, `problem.goal`) where every
    step costs 1 and moves can be undone. The heuristic is called as
    heuristic(state, problem, target) with target = start state for the forward search
    and the goal for the backward search; it must be consistent (Manhattan distance is).

    Open lists are heaps with lazy deletion and states are looked up in dictionaries, so
    each node costs O(log n) instead of a scan of the whole open list.
    """
    start = problem.getStartState()
    goal = problem.goal
    if start == goal:
        return []
    walls = getattr(problem, 'walls', None)
    if walls is not None and walls[goal[0]][goal[1]]:
        util.raiseNotDefined()  # the food is inside a wall: there is no path to it

    EPSILON = 1  # cost of the cheapest edge; every step costs 1 in this domain
    MIRROR = {'North': 'South', 'South': 'North', 'East': 'West', 'West': 'East'}
    INF = float("inf")

    class Direction:
        """Everything one of the two searches needs."""
        def __init__(self, root, search_type):
            self.search_type = search_type  # passed to the heuristic: the start state (forward) or the goal (backward)
            self.g = {}               # best known g for every state that is open or closed
            self.parent = {}          # state -> (previous state, action taken to reach it)
            self.is_open = set()
            self.closed = set()
            self.by_priority = []     # heaps of (key, counter, state, g); stale entries are skipped
            self.by_f = []
            self.by_g = []
            self.counter = 0
            self.add(root, 0, None, None)

        def add(self, state, g, previous, action):
            f = g + heuristic(state, problem, self.search_type)
            self.g[state] = g
            self.parent[state] = (previous, action)
            self.is_open.add(state)
            self.counter += 1
            # smallest priority first; among equal priorities the smallest g (the paper's tie-break)
            heapq.heappush(self.by_priority, ((max(f, 2 * g), g), self.counter, state, g))
            heapq.heappush(self.by_f, (f, self.counter, state, g))
            heapq.heappush(self.by_g, (g, self.counter, state, g))

        def _top(self, heap):
            """Smallest entry whose node is still open at that g (drops stale entries)."""
            while heap:
                _, _, state, g = heap[0]
                if state in self.is_open and self.g[state] == g:
                    return heap[0]
                heapq.heappop(heap)
            return None

        def min_priority(self):
            entry = self._top(self.by_priority)
            return entry[0][0] if entry else INF

        def min_f(self):
            entry = self._top(self.by_f)
            return entry[0] if entry else INF

        def min_g(self):
            entry = self._top(self.by_g)
            return entry[0] if entry else INF

        def pop_best(self):
            entry = self._top(self.by_priority)
            heapq.heappop(self.by_priority)
            state = entry[2]
            self.is_open.discard(state)
            self.closed.add(state)
            return state

        def actions_from_root(self, state):
            actions = []
            while True:
                previous, action = self.parent[state]
                if previous is None:
                    break
                actions.append(action)
                state = previous
            actions.reverse()
            return actions

        def actions_to_root(self, state):
            """The way back to the root, written as moves that walk from `state` to the root."""
            return [MIRROR[a] for a in reversed(self.actions_from_root(state))]

    forward = Direction(start, start)   # starts at Pac-Man, heads for the food
    backward = Direction(goal, goal)    # starts at the food, heads for Pac-Man

    best_cost = INF
    best_actions = None

    while forward.is_open and backward.is_open:
        priority_f, priority_b = forward.min_priority(), backward.min_priority()
        C = min(priority_f, priority_b)

        # No open node can still lead to a path shorter than the best one found
        if best_cost <= max(C, forward.min_f(), backward.min_f(), forward.min_g() + backward.min_g() + EPSILON):
            return best_actions

        # Expand a node with the smallest priority, in the direction that has it
        if C == priority_f:
            me, other = forward, backward
        else:
            me, other = backward, forward
        node = me.pop_best()
        g_node = me.g[node]

        for child, action, _ in problem.getSuccessors(node):
            g_child = g_node + 1  # every step costs 1

            if (child in me.is_open or child in me.closed) and me.g[child] <= g_child:
                continue
            # a better way to reach `child` was found: forget the old entry and reopen it
            me.closed.discard(child)
            me.add(child, g_child, node, action)

            if child in other.is_open:
                total = g_child + other.g[child]
                if total < best_cost:  # only keep a path that is better than the one we have
                    best_cost = total
                    best_actions = forward.actions_from_root(child) + backward.actions_to_root(child)

    if best_actions is not None:
        return best_actions
    util.raiseNotDefined()


# Abbreviations
bfs = breadthFirstSearch
dfs = depthFirstSearch
astar = aStarSearch
ucs = uniformCostSearch
bds = bidirectionalSearch
