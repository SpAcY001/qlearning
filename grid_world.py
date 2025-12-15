"""
Grid World Environment for Q-Learning
20x20 grid with 20% obstacles, start at (0,0), goal at (19,19)
"""

import numpy as np
from collections import deque

# Action definitions
UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3

ACTION_NAMES = ['UP', 'DOWN', 'LEFT', 'RIGHT']
ACTION_DELTAS = {
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1)
}


class GridWorld:
    def __init__(self, size=20, obstacle_ratio=0.2, seed=None):
        """
        Initialize the grid world environment.
        
        Args:
            size: Grid dimensions (size x size)
            obstacle_ratio: Fraction of cells to be obstacles (default 20%)
            seed: Random seed for reproducibility
        """
        self.size = size
        self.obstacle_ratio = obstacle_ratio
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        
        if seed is not None:
            np.random.seed(seed)
        
        # Generate grid with valid path
        self.grid = self._generate_valid_grid()
        
        # Agent state
        self.agent_pos = self.start
        
    def _generate_valid_grid(self):
        """Generate a grid ensuring a path exists from start to goal."""
        max_attempts = 100
        
        for _ in range(max_attempts):
            grid = self._generate_grid()
            if self._path_exists(grid):
                return grid
        
        # Fallback: create a grid with a guaranteed path
        return self._generate_grid_with_path()
    
    def _generate_grid(self):
        """Generate a random grid with obstacles."""
        grid = np.zeros((self.size, self.size), dtype=int)
        
        # Calculate number of obstacles (excluding start and goal)
        total_cells = self.size * self.size
        num_obstacles = int(total_cells * self.obstacle_ratio)
        
        # Get all possible obstacle positions (exclude start and goal)
        all_positions = [(i, j) for i in range(self.size) for j in range(self.size)]
        all_positions.remove(self.start)
        all_positions.remove(self.goal)
        
        # Randomly select obstacle positions
        obstacle_indices = np.random.choice(len(all_positions), size=num_obstacles, replace=False)
        
        for idx in obstacle_indices:
            pos = all_positions[idx]
            grid[pos[0], pos[1]] = 1  # 1 = obstacle
        
        return grid
    
    def _generate_grid_with_path(self):
        """Generate a grid with a guaranteed path (fallback method)."""
        grid = np.zeros((self.size, self.size), dtype=int)
        
        # Create a simple path along the edges
        path_cells = set()
        # Go down from start
        for i in range(self.size):
            path_cells.add((i, 0))
        # Go right to goal
        for j in range(self.size):
            path_cells.add((self.size - 1, j))
        
        # Add obstacles to non-path cells
        total_cells = self.size * self.size
        num_obstacles = int(total_cells * self.obstacle_ratio)
        
        non_path_cells = [(i, j) for i in range(self.size) for j in range(self.size)
                         if (i, j) not in path_cells]
        
        num_obstacles = min(num_obstacles, len(non_path_cells))
        obstacle_indices = np.random.choice(len(non_path_cells), size=num_obstacles, replace=False)
        
        for idx in obstacle_indices:
            pos = non_path_cells[idx]
            grid[pos[0], pos[1]] = 1
        
        return grid
    
    def _path_exists(self, grid):
        """Check if a path exists from start to goal using BFS."""
        if grid[self.start[0], self.start[1]] == 1 or grid[self.goal[0], self.goal[1]] == 1:
            return False
        
        visited = set()
        queue = deque([self.start])
        visited.add(self.start)
        
        while queue:
            current = queue.popleft()
            
            if current == self.goal:
                return True
            
            for action in [UP, DOWN, LEFT, RIGHT]:
                delta = ACTION_DELTAS[action]
                next_pos = (current[0] + delta[0], current[1] + delta[1])
                
                if self._is_valid_position(next_pos, grid) and next_pos not in visited:
                    visited.add(next_pos)
                    queue.append(next_pos)
        
        return False
    
    def _is_valid_position(self, pos, grid=None):
        """Check if a position is within bounds and not an obstacle."""
        if grid is None:
            grid = self.grid
        
        row, col = pos
        if 0 <= row < self.size and 0 <= col < self.size:
            return grid[row, col] == 0
        return False
    
    def reset(self):
        """Reset the agent to the start position."""
        self.agent_pos = self.start
        return self.agent_pos
    
    def step(self, action):
        """
        Take an action in the environment.
        
        Args:
            action: One of UP, DOWN, LEFT, RIGHT
            
        Returns:
            next_state: New agent position
            reward: Reward for this step
            done: Whether the episode is finished
        """
        delta = ACTION_DELTAS[action]
        next_pos = (self.agent_pos[0] + delta[0], self.agent_pos[1] + delta[1])
        
        # Check if move is valid
        if self._is_valid_position(next_pos):
            self.agent_pos = next_pos
        # If invalid, agent stays in place (still gets step penalty)
        
        # Calculate reward
        if self.agent_pos == self.goal:
            reward = 100  # Goal reward
            done = True
        else:
            reward = -1  # Step penalty
            done = False
        
        return self.agent_pos, reward, done
    
    def get_state(self):
        """Get current agent position."""
        return self.agent_pos
    
    def is_obstacle(self, pos):
        """Check if a position is an obstacle."""
        return self.grid[pos[0], pos[1]] == 1
    
    def get_obstacles(self):
        """Get list of all obstacle positions."""
        obstacles = []
        for i in range(self.size):
            for j in range(self.size):
                if self.grid[i, j] == 1:
                    obstacles.append((i, j))
        return obstacles
    
    def find_shortest_path(self):
        """Find the shortest path from start to goal using BFS."""
        visited = {self.start: None}
        queue = deque([self.start])
        
        while queue:
            current = queue.popleft()
            
            if current == self.goal:
                # Reconstruct path
                path = []
                while current is not None:
                    path.append(current)
                    current = visited[current]
                return path[::-1]
            
            for action in [UP, DOWN, LEFT, RIGHT]:
                delta = ACTION_DELTAS[action]
                next_pos = (current[0] + delta[0], current[1] + delta[1])
                
                if self._is_valid_position(next_pos) and next_pos not in visited:
                    visited[next_pos] = current
                    queue.append(next_pos)
        
        return None  # No path found


if __name__ == "__main__":
    # Test the environment
    env = GridWorld(seed=42)
    print(f"Grid created with {len(env.get_obstacles())} obstacles")
    print(f"Start: {env.start}, Goal: {env.goal}")
    
    shortest_path = env.find_shortest_path()
    if shortest_path:
        print(f"Shortest path length: {len(shortest_path)}")
    else:
        print("No path found!")
    
    # Test a few steps
    state = env.reset()
    print(f"Initial state: {state}")
    
    for action in [DOWN, DOWN, RIGHT]:
        next_state, reward, done = env.step(action)
        print(f"Action: {ACTION_NAMES[action]}, State: {next_state}, Reward: {reward}, Done: {done}")

