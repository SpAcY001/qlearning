"""
Q-Learning Agent for Grid World Navigation
"""

import numpy as np
from grid_world import UP, DOWN, LEFT, RIGHT, ACTION_NAMES


class QLearningAgent:
    def __init__(self, grid_size=20, learning_rate=0.1, discount_factor=0.95,
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995):
        """
        Initialize the Q-learning agent.
        
        Args:
            grid_size: Size of the grid (grid_size x grid_size)
            learning_rate: Alpha - learning rate for Q-value updates
            discount_factor: Gamma - discount factor for future rewards
            epsilon_start: Initial exploration rate
            epsilon_end: Minimum exploration rate
            epsilon_decay: Decay rate for epsilon after each episode
        """
        self.grid_size = grid_size
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        
        # Number of actions (UP, DOWN, LEFT, RIGHT)
        self.n_actions = 4
        
        # Initialize Q-table with zeros
        # Shape: (grid_size, grid_size, n_actions)
        self.q_table = np.zeros((grid_size, grid_size, self.n_actions))
        
        # Training statistics
        self.episode_rewards = []
        self.episode_steps = []
        
    def get_action(self, state, training=True):
        """
        Select an action using epsilon-greedy policy.
        
        Args:
            state: Current position (row, col)
            training: If True, use epsilon-greedy; if False, use greedy
            
        Returns:
            action: Selected action (0-3)
        """
        if training and np.random.random() < self.epsilon:
            # Exploration: random action
            return np.random.randint(self.n_actions)
        else:
            # Exploitation: best action from Q-table
            row, col = state
            q_values = self.q_table[row, col]
            # Break ties randomly
            max_q = np.max(q_values)
            best_actions = np.where(q_values == max_q)[0]
            return np.random.choice(best_actions)
    
    def update(self, state, action, reward, next_state, done):
        """
        Update Q-value using the Q-learning update rule.
        
        Q(s,a) = Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]
        
        Args:
            state: Current state (row, col)
            action: Action taken
            reward: Reward received
            next_state: Next state (row, col)
            done: Whether episode is finished
        """
        row, col = state
        next_row, next_col = next_state
        
        current_q = self.q_table[row, col, action]
        
        if done:
            # Terminal state - no future rewards
            target = reward
        else:
            # Q-learning target
            max_next_q = np.max(self.q_table[next_row, next_col])
            target = reward + self.gamma * max_next_q
        
        # Update Q-value
        self.q_table[row, col, action] += self.alpha * (target - current_q)
    
    def decay_epsilon(self):
        """Decay exploration rate after each episode."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def reset_epsilon(self):
        """Reset epsilon to starting value."""
        self.epsilon = self.epsilon_start
    
    def train_episode(self, env, max_steps=1000):
        """
        Train for one episode.
        
        Args:
            env: GridWorld environment
            max_steps: Maximum steps per episode
            
        Returns:
            total_reward: Total reward for the episode
            steps: Number of steps taken
            trajectory: List of (state, action) pairs
        """
        state = env.reset()
        total_reward = 0
        trajectory = [(state, None)]
        
        for step in range(max_steps):
            action = self.get_action(state, training=True)
            next_state, reward, done = env.step(action)
            
            self.update(state, action, reward, next_state, done)
            
            trajectory.append((next_state, action))
            total_reward += reward
            state = next_state
            
            if done:
                break
        
        # Decay epsilon after episode
        self.decay_epsilon()
        
        # Record statistics
        self.episode_rewards.append(total_reward)
        self.episode_steps.append(step + 1)
        
        return total_reward, step + 1, trajectory
    
    def get_optimal_path(self, env, max_steps=1000):
        """
        Get the optimal path using the learned policy (greedy).
        
        Args:
            env: GridWorld environment
            max_steps: Maximum steps to prevent infinite loops
            
        Returns:
            path: List of states from start to goal
        """
        state = env.reset()
        path = [state]
        
        for _ in range(max_steps):
            action = self.get_action(state, training=False)
            next_state, _, done = env.step(action)
            path.append(next_state)
            state = next_state
            
            if done:
                break
        
        return path
    
    def get_policy(self):
        """
        Get the current policy (best action for each state).
        
        Returns:
            policy: 2D array of best actions for each state
        """
        policy = np.argmax(self.q_table, axis=2)
        return policy
    
    def get_q_values(self, state):
        """Get Q-values for a specific state."""
        row, col = state
        return self.q_table[row, col]
    
    def save(self, filepath):
        """Save Q-table to file."""
        np.save(filepath, self.q_table)
    
    def load(self, filepath):
        """Load Q-table from file."""
        self.q_table = np.load(filepath)


def train(env, agent, num_episodes=1500, verbose=True, log_interval=100):
    """
    Train the agent for multiple episodes.
    
    Args:
        env: GridWorld environment
        agent: QLearningAgent
        num_episodes: Number of training episodes
        verbose: Print progress
        log_interval: How often to print progress
        
    Returns:
        trajectories: Dictionary of episode -> trajectory for visualization
    """
    trajectories = {}
    
    # Episodes to record for visualization
    record_episodes = [1, 5, 10, 25, 50, 100, 200, 300, 500, 750, 1000, 1250, 1500]
    record_episodes = [e for e in record_episodes if e <= num_episodes]
    # Also record the last episode
    if num_episodes not in record_episodes:
        record_episodes.append(num_episodes)
    
    for episode in range(1, num_episodes + 1):
        total_reward, steps, trajectory = agent.train_episode(env)
        
        # Record trajectory for selected episodes
        if episode in record_episodes:
            trajectories[episode] = trajectory
        
        if verbose and episode % log_interval == 0:
            avg_reward = np.mean(agent.episode_rewards[-log_interval:])
            avg_steps = np.mean(agent.episode_steps[-log_interval:])
            print(f"Episode {episode}/{num_episodes} | "
                  f"Avg Reward: {avg_reward:.1f} | "
                  f"Avg Steps: {avg_steps:.1f} | "
                  f"Epsilon: {agent.epsilon:.3f}")
    
    return trajectories


if __name__ == "__main__":
    from grid_world import GridWorld
    
    # Create environment and agent
    env = GridWorld(seed=42)
    agent = QLearningAgent()
    
    print("Training Q-learning agent...")
    trajectories = train(env, agent, num_episodes=1000)
    
    print("\nTraining complete!")
    print(f"Final epsilon: {agent.epsilon:.4f}")
    
    # Test the learned policy
    optimal_path = agent.get_optimal_path(env)
    print(f"Optimal path length: {len(optimal_path)}")
    
    # Compare with BFS shortest path
    shortest_path = env.find_shortest_path()
    if shortest_path:
        print(f"BFS shortest path length: {len(shortest_path)}")

