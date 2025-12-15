"""
Visualization and Video Generation for Q-Learning Grid World
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for video generation
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, FFMpegWriter
import matplotlib.colors as mcolors
import os


class GridVisualizer:
    def __init__(self, env, figsize=(10, 10)):
        """
        Initialize the visualizer.
        
        Args:
            env: GridWorld environment
            figsize: Figure size for matplotlib
        """
        self.env = env
        self.figsize = figsize
        self.size = env.size
        
        # Color scheme - modern dark theme
        self.colors = {
            'background': '#1a1a2e',
            'grid_lines': '#16213e',
            'empty_cell': '#0f3460',
            'obstacle': '#e94560',
            'start': '#00ff88',
            'goal': '#ffd700',
            'agent': '#00d4ff',
            'path': '#7b2cbf',
            'optimal_path': '#00ff88',
            'text': '#ffffff'
        }
        
    def create_frame(self, agent_pos, episode=None, step=None, total_steps=None,
                     path=None, show_optimal=False, optimal_path=None, title_suffix=""):
        """
        Create a single frame of the visualization.
        
        Args:
            agent_pos: Current agent position (row, col)
            episode: Episode number (optional)
            step: Current step in episode (optional)
            total_steps: Total steps in episode (optional)
            path: Path taken so far (list of positions)
            show_optimal: Whether to show optimal path
            optimal_path: The optimal path to display
            title_suffix: Additional text for title
            
        Returns:
            fig: matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        fig.patch.set_facecolor(self.colors['background'])
        ax.set_facecolor(self.colors['background'])
        
        # Draw grid
        for i in range(self.size):
            for j in range(self.size):
                pos = (i, j)
                
                # Determine cell color
                if pos == self.env.goal:
                    color = self.colors['goal']
                    alpha = 0.8
                elif pos == self.env.start:
                    color = self.colors['start']
                    alpha = 0.5
                elif self.env.is_obstacle(pos):
                    color = self.colors['obstacle']
                    alpha = 0.9
                else:
                    color = self.colors['empty_cell']
                    alpha = 0.6
                
                # Draw cell
                rect = patches.Rectangle(
                    (j, self.size - 1 - i), 1, 1,
                    linewidth=0.5,
                    edgecolor=self.colors['grid_lines'],
                    facecolor=color,
                    alpha=alpha
                )
                ax.add_patch(rect)
        
        # Draw path if provided
        if path and len(path) > 1:
            path_color = self.colors['optimal_path'] if show_optimal else self.colors['path']
            for idx, pos in enumerate(path[:-1]):
                next_pos = path[idx + 1]
                # Draw line between consecutive positions
                y1 = self.size - 1 - pos[0] + 0.5
                x1 = pos[1] + 0.5
                y2 = self.size - 1 - next_pos[0] + 0.5
                x2 = next_pos[1] + 0.5
                ax.plot([x1, x2], [y1, y2], color=path_color, linewidth=2, alpha=0.7)
        
        # Draw optimal path if specified
        if show_optimal and optimal_path and len(optimal_path) > 1:
            for idx, pos in enumerate(optimal_path[:-1]):
                next_pos = optimal_path[idx + 1]
                y1 = self.size - 1 - pos[0] + 0.5
                x1 = pos[1] + 0.5
                y2 = self.size - 1 - next_pos[0] + 0.5
                x2 = next_pos[1] + 0.5
                ax.plot([x1, x2], [y1, y2], color=self.colors['optimal_path'], 
                       linewidth=3, alpha=0.9)
        
        # Draw agent
        if agent_pos:
            agent_circle = patches.Circle(
                (agent_pos[1] + 0.5, self.size - 1 - agent_pos[0] + 0.5),
                0.35,
                facecolor=self.colors['agent'],
                edgecolor='white',
                linewidth=2
            )
            ax.add_patch(agent_circle)
        
        # Draw start and goal markers
        # Start marker (S)
        ax.text(0.5, self.size - 0.5, 'S', fontsize=12, fontweight='bold',
               color='white', ha='center', va='center')
        # Goal marker (G)
        ax.text(self.size - 0.5, 0.5, 'G', fontsize=12, fontweight='bold',
               color='black', ha='center', va='center')
        
        # Set axis properties
        ax.set_xlim(0, self.size)
        ax.set_ylim(0, self.size)
        ax.set_aspect('equal')
        ax.axis('off')
        
        # Title
        title_parts = ["Q-Learning Grid World"]
        if episode is not None:
            title_parts.append(f"Episode: {episode}")
        if step is not None and total_steps is not None:
            title_parts.append(f"Step: {step}/{total_steps}")
        elif step is not None:
            title_parts.append(f"Step: {step}")
        if title_suffix:
            title_parts.append(title_suffix)
        
        title = " | ".join(title_parts)
        ax.set_title(title, fontsize=14, color=self.colors['text'], pad=10)
        
        plt.tight_layout()
        return fig
    
    def save_frame(self, fig, filepath):
        """Save a frame to file."""
        fig.savefig(filepath, facecolor=fig.get_facecolor(), 
                   edgecolor='none', dpi=100, bbox_inches='tight')
        plt.close(fig)


def create_training_video(env, trajectories, agent, output_path, fps=15):
    """
    Create a video showing the entire learning process.
    
    Args:
        env: GridWorld environment
        trajectories: Dictionary of episode -> trajectory
        agent: Trained QLearningAgent
        output_path: Path to save the video
        fps: Frames per second
    """
    visualizer = GridVisualizer(env)
    frames = []
    
    # Sort episodes
    episodes = sorted(trajectories.keys())
    
    print(f"Creating video with {len(episodes)} episodes...")
    
    # Create frames for each recorded episode
    for ep_idx, episode in enumerate(episodes):
        trajectory = trajectories[episode]
        total_steps = len(trajectory) - 1
        
        print(f"  Processing episode {episode} ({ep_idx + 1}/{len(episodes)})...")
        
        # Sample frames from trajectory (don't show every single step for long episodes)
        if total_steps <= 50:
            step_indices = list(range(len(trajectory)))
        else:
            # Show first 20, some middle, and last 20 steps
            step_indices = list(range(20))
            middle_samples = np.linspace(20, total_steps - 20, 20, dtype=int).tolist()
            step_indices.extend(middle_samples)
            step_indices.extend(list(range(max(total_steps - 20, 20), total_steps + 1)))
            step_indices = sorted(set(step_indices))
        
        # Build path up to each step
        for step_idx in step_indices:
            pos = trajectory[step_idx][0]
            path_so_far = [t[0] for t in trajectory[:step_idx + 1]]
            
            fig = visualizer.create_frame(
                agent_pos=pos,
                episode=episode,
                step=step_idx,
                total_steps=total_steps,
                path=path_so_far
            )
            
            # Convert figure to numpy array
            fig.canvas.draw()
            frame = np.array(fig.canvas.renderer.buffer_rgba())[:, :, :3]
            frames.append(frame)
            plt.close(fig)
    
    # Add final optimal path visualization
    print("  Adding final optimal path...")
    optimal_path = agent.get_optimal_path(env)
    
    # Show optimal path building up
    for i in range(1, len(optimal_path) + 1):
        fig = visualizer.create_frame(
            agent_pos=optimal_path[i - 1] if i > 0 else optimal_path[0],
            path=optimal_path[:i],
            show_optimal=True,
            title_suffix=f"FINAL OPTIMAL PATH (Length: {len(optimal_path)})"
        )
        fig.canvas.draw()
        frame = np.array(fig.canvas.renderer.buffer_rgba())[:, :, :3]
        frames.append(frame)
        plt.close(fig)
    
    # Hold the final frame for a few seconds
    for _ in range(fps * 3):  # 3 seconds
        frames.append(frames[-1])
    
    # Write video using OpenCV
    print(f"Writing video to {output_path}...")
    
    try:
        import cv2
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame in frames:
            # Convert RGB to BGR for OpenCV
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)
        
        out.release()
        print(f"Video saved successfully! Total frames: {len(frames)}")
        
    except ImportError:
        print("OpenCV not available, trying matplotlib animation...")
        # Fallback to matplotlib animation
        fig, ax = plt.subplots(figsize=(10, 10))
        
        def update(frame_idx):
            ax.clear()
            ax.imshow(frames[frame_idx])
            ax.axis('off')
            return []
        
        anim = FuncAnimation(fig, update, frames=len(frames), interval=1000/fps, blit=True)
        anim.save(output_path, writer='ffmpeg', fps=fps)
        plt.close(fig)
        print(f"Video saved successfully! Total frames: {len(frames)}")


def create_learning_curve_plot(agent, output_path):
    """
    Create a plot showing the learning curves.
    
    Args:
        agent: Trained QLearningAgent
        output_path: Path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#1a1a2e')
    
    episodes = range(1, len(agent.episode_rewards) + 1)
    
    # Smooth the curves with moving average
    window = 50
    
    # Plot rewards
    ax1 = axes[0]
    ax1.set_facecolor('#0f3460')
    ax1.plot(episodes, agent.episode_rewards, alpha=0.3, color='#00d4ff', label='Raw')
    if len(agent.episode_rewards) >= window:
        smoothed_rewards = np.convolve(agent.episode_rewards, 
                                        np.ones(window)/window, mode='valid')
        ax1.plot(range(window, len(agent.episode_rewards) + 1), smoothed_rewards, 
                color='#00ff88', linewidth=2, label=f'Moving Avg ({window})')
    ax1.set_xlabel('Episode', color='white')
    ax1.set_ylabel('Total Reward', color='white')
    ax1.set_title('Episode Rewards Over Training', color='white')
    ax1.tick_params(colors='white')
    ax1.legend(facecolor='#1a1a2e', edgecolor='white', labelcolor='white')
    ax1.grid(True, alpha=0.3)
    
    # Plot steps
    ax2 = axes[1]
    ax2.set_facecolor('#0f3460')
    ax2.plot(episodes, agent.episode_steps, alpha=0.3, color='#ffd700', label='Raw')
    if len(agent.episode_steps) >= window:
        smoothed_steps = np.convolve(agent.episode_steps, 
                                      np.ones(window)/window, mode='valid')
        ax2.plot(range(window, len(agent.episode_steps) + 1), smoothed_steps, 
                color='#e94560', linewidth=2, label=f'Moving Avg ({window})')
    ax2.set_xlabel('Episode', color='white')
    ax2.set_ylabel('Steps to Goal', color='white')
    ax2.set_title('Steps per Episode Over Training', color='white')
    ax2.tick_params(colors='white')
    ax2.legend(facecolor='#1a1a2e', edgecolor='white', labelcolor='white')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor(), 
               edgecolor='none', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Learning curve plot saved to {output_path}")


if __name__ == "__main__":
    from grid_world import GridWorld
    from q_learning import QLearningAgent, train
    
    # Quick test
    env = GridWorld(seed=42)
    visualizer = GridVisualizer(env)
    
    # Create a test frame
    fig = visualizer.create_frame(
        agent_pos=(5, 5),
        episode=1,
        step=10,
        total_steps=100
    )
    
    os.makedirs("output", exist_ok=True)
    visualizer.save_frame(fig, "output/test_frame.png")
    print("Test frame saved to output/test_frame.png")

