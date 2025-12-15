#!/usr/bin/env python3
"""
Main script for Q-Learning Grid World Assignment
Trains an agent to navigate from (0,0) to (19,19) in a 20x20 grid with obstacles.
Produces a video showing the learning process and final optimal path.
"""

import os
import numpy as np
from grid_world import GridWorld
from q_learning import QLearningAgent, train
from visualize import create_training_video, create_learning_curve_plot, GridVisualizer


def main():
    # Configuration
    GRID_SIZE = 20
    OBSTACLE_RATIO = 0.2  # 20% obstacles
    NUM_EPISODES = 1500
    RANDOM_SEED = 42
    
    # Q-learning hyperparameters
    LEARNING_RATE = 0.1
    DISCOUNT_FACTOR = 0.95
    EPSILON_START = 1.0
    EPSILON_END = 0.01
    EPSILON_DECAY = 0.995
    
    # Output configuration
    OUTPUT_DIR = "output"
    VIDEO_PATH = os.path.join(OUTPUT_DIR, "training_video.mp4")
    CURVE_PATH = os.path.join(OUTPUT_DIR, "learning_curves.png")
    QTABLE_PATH = os.path.join(OUTPUT_DIR, "q_table.npy")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=" * 60)
    print("Q-Learning Grid World Training")
    print("=" * 60)
    
    # Create environment
    print(f"\n[1/5] Creating {GRID_SIZE}x{GRID_SIZE} grid environment...")
    env = GridWorld(size=GRID_SIZE, obstacle_ratio=OBSTACLE_RATIO, seed=RANDOM_SEED)
    
    num_obstacles = len(env.get_obstacles())
    print(f"  - Grid size: {GRID_SIZE}x{GRID_SIZE}")
    print(f"  - Obstacles: {num_obstacles} ({100*num_obstacles/(GRID_SIZE*GRID_SIZE):.1f}%)")
    print(f"  - Start: {env.start}")
    print(f"  - Goal: {env.goal}")
    
    # Verify path exists
    shortest_path = env.find_shortest_path()
    if shortest_path:
        print(f"  - Shortest path exists (length: {len(shortest_path)})")
    else:
        print("  - ERROR: No path exists! Regenerating grid...")
        env = GridWorld(size=GRID_SIZE, obstacle_ratio=OBSTACLE_RATIO)
    
    # Create agent
    print(f"\n[2/5] Initializing Q-learning agent...")
    agent = QLearningAgent(
        grid_size=GRID_SIZE,
        learning_rate=LEARNING_RATE,
        discount_factor=DISCOUNT_FACTOR,
        epsilon_start=EPSILON_START,
        epsilon_end=EPSILON_END,
        epsilon_decay=EPSILON_DECAY
    )
    print(f"  - Learning rate (α): {LEARNING_RATE}")
    print(f"  - Discount factor (γ): {DISCOUNT_FACTOR}")
    print(f"  - Epsilon: {EPSILON_START} → {EPSILON_END} (decay: {EPSILON_DECAY})")
    print(f"  - Q-table shape: {agent.q_table.shape}")
    
    # Train agent
    print(f"\n[3/5] Training for {NUM_EPISODES} episodes...")
    print("-" * 60)
    trajectories = train(env, agent, num_episodes=NUM_EPISODES, verbose=True, log_interval=100)
    print("-" * 60)
    
    # Analyze results
    print(f"\n[4/5] Analyzing results...")
    
    # Get final optimal path
    optimal_path = agent.get_optimal_path(env)
    print(f"  - Final epsilon: {agent.epsilon:.4f}")
    print(f"  - Learned optimal path length: {len(optimal_path)}")
    
    if shortest_path:
        print(f"  - BFS shortest path length: {len(shortest_path)}")
        if len(optimal_path) == len(shortest_path):
            print("  - ✓ Agent learned the optimal path!")
        else:
            diff = len(optimal_path) - len(shortest_path)
            print(f"  - Path is {diff} steps longer than optimal")
    
    # Final episode statistics
    last_100_rewards = np.mean(agent.episode_rewards[-100:])
    last_100_steps = np.mean(agent.episode_steps[-100:])
    print(f"  - Last 100 episodes avg reward: {last_100_rewards:.1f}")
    print(f"  - Last 100 episodes avg steps: {last_100_steps:.1f}")
    
    # Save Q-table
    agent.save(QTABLE_PATH)
    print(f"  - Q-table saved to {QTABLE_PATH}")
    
    # Create learning curve plot
    create_learning_curve_plot(agent, CURVE_PATH)
    
    # Generate video
    print(f"\n[5/5] Generating training video...")
    create_training_video(env, trajectories, agent, VIDEO_PATH, fps=15)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"\nOutput files:")
    print(f"  - Video: {VIDEO_PATH}")
    print(f"  - Learning curves: {CURVE_PATH}")
    print(f"  - Q-table: {QTABLE_PATH}")
    
    # Print the optimal path
    print(f"\nOptimal path ({len(optimal_path)} steps):")
    print(f"  Start: {optimal_path[0]}")
    for i, pos in enumerate(optimal_path[1:-1], 1):
        if i <= 5 or i > len(optimal_path) - 7:
            print(f"  Step {i}: {pos}")
        elif i == 6:
            print(f"  ... ({len(optimal_path) - 12} more steps) ...")
    print(f"  Goal: {optimal_path[-1]}")


if __name__ == "__main__":
    main()
