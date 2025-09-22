#!/usr/bin/env python3
"""
Q-Learning Grid World - Beginner Reinforcement Learning Project

This project implements Q-Learning to solve a grid world navigation problem,
demonstrating fundamental reinforcement learning concepts.

Author: AI Learning Assistant
Project: Beginner AI Projects Series
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class GridWorld:
    """
    Grid World Environment for Reinforcement Learning
    
    A discrete navigation environment where an agent must learn to reach
    a goal while avoiding obstacles and minimizing steps.
    """
    
    def __init__(self, size=(8, 8), start_pos=(0, 0), goal_pos=(7, 7)):
        self.size = size
        self.start_pos = start_pos
        self.goal_pos = goal_pos
        self.current_pos = start_pos
        
        # Action space: 0=Up, 1=Down, 2=Left, 3=Right
        self.actions = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        self.action_names = ['Up', 'Down', 'Left', 'Right']
        self.n_actions = len(self.actions)
        
        # Grid components
        self.obstacles = set()
        self.rewards = {}
        self.penalties = {}
        
        # Episode tracking
        self.episode_steps = 0
        self.max_steps = size[0] * size[1] * 2  # Prevent infinite episodes
        
        # Default rewards
        self.default_step_reward = -1  # Small penalty for each step
        self.goal_reward = 100
        self.obstacle_penalty = -10
        self.wall_penalty = -10
        
        self._setup_default_rewards()
    
    def _setup_default_rewards(self):
        """Setup default reward structure"""
        # Goal reward
        self.rewards[self.goal_pos] = self.goal_reward
        
        # Default step penalty (encourage efficiency)
        self.step_penalty = self.default_step_reward
    
    def add_obstacles(self, obstacle_positions):
        """Add obstacles to the grid"""
        for pos in obstacle_positions:
            if self._is_valid_position(pos) and pos != self.start_pos and pos != self.goal_pos:
                self.obstacles.add(pos)
                self.penalties[pos] = self.obstacle_penalty
    
    def add_reward(self, position, reward_value):
        """Add a reward at a specific position"""
        if self._is_valid_position(position):
            self.rewards[position] = reward_value
    
    def _is_valid_position(self, pos):
        """Check if position is within grid bounds"""
        x, y = pos
        return 0 <= x < self.size[0] and 0 <= y < self.size[1]
    
    def _get_state_index(self, pos):
        """Convert position to state index"""
        x, y = pos
        return y * self.size[0] + x
    
    def _get_position_from_state(self, state_index):
        """Convert state index to position"""
        x = state_index % self.size[0]
        y = state_index // self.size[0]
        return (x, y)
    
    def reset(self):
        """Reset environment to start state"""
        self.current_pos = self.start_pos
        self.episode_steps = 0
        return self._get_state_index(self.current_pos)
    
    def step(self, action):
        """Execute action and return next state, reward, done"""
        self.episode_steps += 1
        
        # Calculate new position
        dx, dy = self.actions[action]
        new_x = self.current_pos[0] + dx
        new_y = self.current_pos[1] + dy
        new_pos = (new_x, new_y)
        
        # Check boundaries
        if not self._is_valid_position(new_pos):
            # Hit wall - stay in place, get penalty
            reward = self.wall_penalty
            done = False
        elif new_pos in self.obstacles:
            # Hit obstacle - stay in place, get penalty
            reward = self.obstacle_penalty
            done = False
        else:
            # Valid move
            self.current_pos = new_pos
            
            # Calculate reward
            if new_pos == self.goal_pos:
                reward = self.goal_reward
                done = True
            elif new_pos in self.rewards:
                reward = self.rewards[new_pos] + self.step_penalty
                done = False
            else:
                reward = self.step_penalty
                done = False
        
        # Check if episode should end (max steps reached)
        if self.episode_steps >= self.max_steps:
            done = True
            reward -= 50  # Additional penalty for taking too long
        
        next_state = self._get_state_index(self.current_pos)
        
        return next_state, reward, done
    
    def get_state_size(self):
        """Get total number of states"""
        return self.size[0] * self.size[1]
    
    def render(self, agent=None, show_q_values=False):
        """Visualize the grid world"""
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        
        # Create grid
        grid = np.zeros(self.size)
        
        # Color coding: 0=empty, 1=obstacle, 2=goal, 3=agent, 4=start
        for pos in self.obstacles:
            grid[pos[1], pos[0]] = 1
        
        grid[self.goal_pos[1], self.goal_pos[0]] = 2
        grid[self.current_pos[1], self.current_pos[0]] = 3
        
        if self.start_pos != self.current_pos:
            grid[self.start_pos[1], self.start_pos[0]] = 4
        
        # Define colors
        colors = ['white', 'black', 'green', 'red', 'blue']
        labels = ['Empty', 'Obstacle', 'Goal', 'Agent', 'Start']
        
        # Create custom colormap
        from matplotlib.colors import ListedColormap
        cmap = ListedColormap(colors[:5])
        
        # Plot grid
        im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=4)
        
        # Add grid lines
        ax.set_xticks(np.arange(-0.5, self.size[0], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, self.size[1], 1), minor=True)
        ax.grid(which="minor", color="gray", linestyle='-', linewidth=1)
        
        # Add position labels
        for y in range(self.size[1]):
            for x in range(self.size[0]):
                ax.text(x, y, f'({x},{y})', ha='center', va='center', 
                       fontsize=8, color='gray', alpha=0.7)
        
        # Show Q-values if agent provided
        if agent and show_q_values:
            self._add_q_value_arrows(ax, agent)
        
        ax.set_title('Grid World Environment')
        ax.set_xlabel('X Position')
        ax.set_ylabel('Y Position')
        
        # Create legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=colors[i], label=labels[i]) for i in range(5)]
        ax.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1, 0.5))
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def _add_q_value_arrows(self, ax, agent):
        """Add arrows showing learned policy"""
        for y in range(self.size[1]):
            for x in range(self.size[0]):
                pos = (x, y)
                if pos not in self.obstacles:
                    state = self._get_state_index(pos)
                    best_action = np.argmax(agent.q_table[state])
                    
                    # Arrow directions
                    dx, dy = self.actions[best_action]
                    dx *= 0.3  # Scale for visibility
                    dy *= -0.3  # Flip y for matplotlib
                    
                    ax.arrow(x, y, dx, dy, head_width=0.1, head_length=0.1, 
                            fc='purple', ec='purple', alpha=0.7)

class QLearningAgent:
    """
    Q-Learning Agent for Grid World Navigation
    
    Implements the Q-Learning algorithm with epsilon-greedy exploration
    to learn optimal policies in discrete environments.
    """
    
    def __init__(self, state_size, action_size, learning_rate=0.1, 
                 discount_factor=0.95, epsilon=0.1, epsilon_decay=0.995, 
                 epsilon_min=0.01):
        
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Initialize Q-table
        self.q_table = np.zeros((state_size, action_size))
        
        # Training statistics
        self.training_stats = {
            'episode_rewards': [],
            'episode_steps': [],
            'epsilon_values': [],
            'q_value_changes': []
        }
        
        # For tracking Q-value changes
        self.prev_q_table = np.copy(self.q_table)
    
    def choose_action(self, state, training=True):
        """Choose action using epsilon-greedy policy"""
        
        if training and np.random.random() < self.epsilon:
            # Exploration: random action
            return np.random.randint(self.action_size)
        else:
            # Exploitation: best known action
            return np.argmax(self.q_table[state])
    
    def update_q_value(self, state, action, reward, next_state, done):
        """Update Q-value using Q-learning update rule"""
        
        # Current Q-value
        current_q = self.q_table[state, action]
        
        # Calculate target Q-value
        if done:
            target_q = reward
        else:
            # Q-learning: max Q-value of next state
            target_q = reward + self.discount_factor * np.max(self.q_table[next_state])
        
        # Update Q-value using learning rate
        self.q_table[state, action] = current_q + self.learning_rate * (target_q - current_q)
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def get_policy(self):
        """Extract policy from Q-table"""
        policy = np.argmax(self.q_table, axis=1)
        return policy
    
    def get_value_function(self):
        """Extract value function from Q-table"""
        value_function = np.max(self.q_table, axis=1)
        return value_function
    
    def track_training_stats(self, episode_reward, episode_steps):
        """Track training statistics"""
        self.training_stats['episode_rewards'].append(episode_reward)
        self.training_stats['episode_steps'].append(episode_steps)
        self.training_stats['epsilon_values'].append(self.epsilon)
        
        # Calculate Q-value change
        q_change = np.mean(np.abs(self.q_table - self.prev_q_table))
        self.training_stats['q_value_changes'].append(q_change)
        self.prev_q_table = np.copy(self.q_table)

class QLearningTrainer:
    """
    Training Manager for Q-Learning in Grid World
    
    Handles the complete training process including episode management,
    progress tracking, and visualization of learning progress.
    """
    
    def __init__(self, environment, agent):
        self.environment = environment
        self.agent = agent
        self.training_history = defaultdict(list)
    
    def train(self, num_episodes=1000, print_frequency=100):
        """Train the Q-Learning agent"""
        
        print("🤖 Starting Q-Learning Training")
        print("=" * 35)
        print(f"Episodes: {num_episodes}")
        print(f"Environment: {self.environment.size[0]}x{self.environment.size[1]} grid")
        print(f"Learning Rate: {self.agent.learning_rate}")
        print(f"Discount Factor: {self.agent.discount_factor}")
        print(f"Initial Epsilon: {self.agent.epsilon}")
        print()
        
        for episode in range(num_episodes):
            # Reset environment
            state = self.environment.reset()
            episode_reward = 0
            episode_steps = 0
            done = False
            
            # Run episode
            while not done:
                # Choose action
                action = self.agent.choose_action(state, training=True)
                
                # Take action
                next_state, reward, done = self.environment.step(action)
                
                # Update Q-value
                self.agent.update_q_value(state, action, reward, next_state, done)
                
                # Update state and tracking
                state = next_state
                episode_reward += reward
                episode_steps += 1
            
            # Decay epsilon
            self.agent.decay_epsilon()
            
            # Track statistics
            self.agent.track_training_stats(episode_reward, episode_steps)
            
            # Print progress
            if (episode + 1) % print_frequency == 0:
                avg_reward = np.mean(self.agent.training_stats['episode_rewards'][-print_frequency:])
                avg_steps = np.mean(self.agent.training_stats['episode_steps'][-print_frequency:])
                
                print(f"Episode {episode + 1:4d}: "
                      f"Avg Reward = {avg_reward:6.2f}, "
                      f"Avg Steps = {avg_steps:5.1f}, "
                      f"Epsilon = {self.agent.epsilon:.3f}")
        
        print("\n✅ Training Complete!")
        
        # Final performance
        final_rewards = self.agent.training_stats['episode_rewards'][-100:]
        print(f"Final 100 episodes average reward: {np.mean(final_rewards):.2f}")
        
        return self.agent.training_stats
    
    def evaluate_agent(self, num_episodes=100):
        """Evaluate trained agent performance"""
        
        print(f"\n📊 Evaluating Agent Performance ({num_episodes} episodes)")
        print("=" * 50)
        
        episode_rewards = []
        episode_steps = []
        success_count = 0
        
        for episode in range(num_episodes):
            state = self.environment.reset()
            episode_reward = 0
            episode_steps_count = 0
            done = False
            
            while not done:
                # Use greedy policy (no exploration)
                action = self.agent.choose_action(state, training=False)
                state, reward, done = self.environment.step(action)
                episode_reward += reward
                episode_steps_count += 1
            
            episode_rewards.append(episode_reward)
            episode_steps.append(episode_steps_count)
            
            # Check if reached goal
            if self.environment.current_pos == self.environment.goal_pos:
                success_count += 1
        
        # Calculate metrics
        avg_reward = np.mean(episode_rewards)
        avg_steps = np.mean(episode_steps)
        success_rate = success_count / num_episodes
        
        print(f"Average Reward: {avg_reward:.2f} ± {np.std(episode_rewards):.2f}")
        print(f"Average Steps: {avg_steps:.1f} ± {np.std(episode_steps):.1f}")
        print(f"Success Rate: {success_rate:.1%}")
        print(f"Best Episode Reward: {np.max(episode_rewards):.2f}")
        print(f"Minimum Steps to Goal: {np.min([s for s, r in zip(episode_steps, episode_rewards) if r > 50])}")
        
        return {
            'avg_reward': avg_reward,
            'avg_steps': avg_steps,
            'success_rate': success_rate,
            'episode_rewards': episode_rewards,
            'episode_steps': episode_steps
        }
    
    def visualize_training_progress(self):
        """Visualize training progress and learning curves"""
        
        print("\n📈 Training Progress Visualization")
        print("=" * 35)
        
        stats = self.agent.training_stats
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Episode Rewards
        episodes = range(len(stats['episode_rewards']))
        
        # Moving average
        window_size = min(100, len(stats['episode_rewards']) // 10)
        moving_avg_rewards = pd.Series(stats['episode_rewards']).rolling(window=window_size).mean()
        
        axes[0, 0].plot(episodes, stats['episode_rewards'], alpha=0.3, color='blue', label='Episode Rewards')
        axes[0, 0].plot(episodes, moving_avg_rewards, color='red', linewidth=2, label=f'Moving Average ({window_size})')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].set_title('Learning Progress: Episode Rewards')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Episode Steps
        moving_avg_steps = pd.Series(stats['episode_steps']).rolling(window=window_size).mean()
        
        axes[0, 1].plot(episodes, stats['episode_steps'], alpha=0.3, color='green', label='Episode Steps')
        axes[0, 1].plot(episodes, moving_avg_steps, color='orange', linewidth=2, label=f'Moving Average ({window_size})')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Steps to Goal')
        axes[0, 1].set_title('Efficiency: Steps per Episode')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Epsilon Decay
        axes[1, 0].plot(episodes, stats['epsilon_values'], color='purple', linewidth=2)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Epsilon Value')
        axes[1, 0].set_title('Exploration Rate Decay')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Q-Value Changes
        axes[1, 1].plot(episodes[1:], stats['q_value_changes'][1:], color='brown', linewidth=2)
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Average Q-Value Change')
        axes[1, 1].set_title('Q-Table Convergence')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def visualize_learned_policy(self):
        """Visualize the learned policy and Q-values"""
        
        print("\n🧠 Learned Policy Visualization")
        print("=" * 30)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1. Policy arrows
        policy = self.agent.get_policy()
        grid_policy = policy.reshape(self.environment.size[1], self.environment.size[0])
        
        # Create policy visualization
        im1 = axes[0].imshow(np.zeros(self.environment.size), cmap='gray', alpha=0.3)
        
        # Add arrows for policy
        for y in range(self.environment.size[1]):
            for x in range(self.environment.size[0]):
                pos = (x, y)
                if pos not in self.environment.obstacles and pos != self.environment.goal_pos:
                    state = self.environment._get_state_index(pos)
                    action = policy[state]
                    
                    dx, dy = self.environment.actions[action]
                    dx *= 0.3
                    dy *= -0.3  # Flip for matplotlib
                    
                    color = 'blue' if pos != self.environment.start_pos else 'red'
                    axes[0].arrow(x, y, dx, dy, head_width=0.15, head_length=0.15, 
                                fc=color, ec=color, alpha=0.8)
        
        # Mark special positions
        start_x, start_y = self.environment.start_pos
        goal_x, goal_y = self.environment.goal_pos
        
        axes[0].scatter(start_x, start_y, c='red', s=200, marker='s', label='Start', alpha=0.8)
        axes[0].scatter(goal_x, goal_y, c='green', s=200, marker='*', label='Goal', alpha=0.8)
        
        # Mark obstacles
        for obs in self.environment.obstacles:
            axes[0].scatter(obs[0], obs[1], c='black', s=200, marker='X', alpha=0.8)
        
        axes[0].set_title('Learned Policy (Arrows show best actions)')
        axes[0].set_xlabel('X Position')
        axes[0].set_ylabel('Y Position')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 2. Value function heatmap
        value_function = self.agent.get_value_function()
        value_grid = value_function.reshape(self.environment.size[1], self.environment.size[0])
        
        im2 = axes[1].imshow(value_grid, cmap='viridis', interpolation='nearest')
        
        # Add value text
        for y in range(self.environment.size[1]):
            for x in range(self.environment.size[0]):
                state = self.environment._get_state_index((x, y))
                value = value_function[state]
                axes[1].text(x, y, f'{value:.1f}', ha='center', va='center', 
                           color='white' if value < np.mean(value_function) else 'black')
        
        axes[1].set_title('State Value Function')
        axes[1].set_xlabel('X Position')
        axes[1].set_ylabel('Y Position')
        
        # Add colorbar
        plt.colorbar(im2, ax=axes[1], label='State Value')
        
        plt.tight_layout()
        plt.show()
    
    def demonstrate_learned_behavior(self):
        """Demonstrate the agent's learned behavior"""
        
        print("\n🎯 Demonstrating Learned Behavior")
        print("=" * 35)
        
        # Reset environment
        state = self.environment.reset()
        path = [self.environment.current_pos]
        total_reward = 0
        steps = 0
        done = False
        
        print(f"Starting at: {self.environment.current_pos}")
        print(f"Goal at: {self.environment.goal_pos}")
        print()
        
        # Run one episode
        while not done and steps < 50:  # Safety limit
            action = self.agent.choose_action(state, training=False)
            action_name = self.environment.action_names[action]
            
            state, reward, done = self.environment.step(action)
            path.append(self.environment.current_pos)
            total_reward += reward
            steps += 1
            
            print(f"Step {steps}: Action={action_name}, Position={self.environment.current_pos}, Reward={reward:.1f}")
        
        print(f"\nEpisode completed!")
        print(f"Total steps: {steps}")
        print(f"Total reward: {total_reward:.2f}")
        print(f"Success: {'Yes' if self.environment.current_pos == self.environment.goal_pos else 'No'}")
        print(f"Path: {' -> '.join(map(str, path))}")
        
        # Visualize path
        self.visualize_path(path)
        
        return path, total_reward, steps
    
    def visualize_path(self, path):
        """Visualize the agent's path through the grid"""
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        
        # Create base grid
        grid = np.zeros(self.environment.size)
        
        # Mark obstacles
        for pos in self.environment.obstacles:
            grid[pos[1], pos[0]] = 1
        
        # Mark goal
        grid[self.environment.goal_pos[1], self.environment.goal_pos[0]] = 2
        
        # Plot grid
        im = ax.imshow(grid, cmap='RdYlBu_r', alpha=0.5)
        
        # Plot path
        path_x = [pos[0] for pos in path]
        path_y = [pos[1] for pos in path]
        
        ax.plot(path_x, path_y, 'ro-', linewidth=3, markersize=8, alpha=0.8, label='Agent Path')
        
        # Mark start and goal
        ax.scatter(path[0][0], path[0][1], c='blue', s=300, marker='s', label='Start', alpha=0.9)
        ax.scatter(self.environment.goal_pos[0], self.environment.goal_pos[1], 
                  c='green', s=300, marker='*', label='Goal', alpha=0.9)
        
        # Add step numbers
        for i, (x, y) in enumerate(path):
            ax.text(x, y, str(i), ha='center', va='center', 
                   fontweight='bold', fontsize=10, color='white')
        
        ax.set_title('Agent\'s Path Through Grid World')
        ax.set_xlabel('X Position')
        ax.set_ylabel('Y Position')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

def create_sample_environments():
    """Create different grid world configurations for testing"""
    
    environments = {}
    
    # 1. Simple environment
    env1 = GridWorld(size=(5, 5), start_pos=(0, 0), goal_pos=(4, 4))
    env1.add_obstacles([(1, 1), (2, 2), (3, 3)])
    environments['simple'] = env1
    
    # 2. Maze-like environment
    env2 = GridWorld(size=(8, 8), start_pos=(0, 0), goal_pos=(7, 7))
    env2.add_obstacles([
        (1, 1), (1, 2), (1, 3), (1, 4), (1, 5),
        (3, 1), (3, 2), (3, 3), (3, 4), (3, 5),
        (5, 2), (5, 3), (5, 4), (5, 5), (5, 6)
    ])
    environments['maze'] = env2
    
    # 3. Large environment
    env3 = GridWorld(size=(10, 10), start_pos=(0, 0), goal_pos=(9, 9))
    env3.add_obstacles([
        (2, 2), (2, 3), (2, 4), (2, 5),
        (4, 1), (4, 2), (4, 3), (4, 4),
        (6, 5), (6, 6), (6, 7), (6, 8),
        (7, 2), (8, 2), (8, 3), (8, 4)
    ])
    environments['large'] = env3
    
    return environments

def run_hyperparameter_experiment():
    """Experiment with different hyperparameters"""
    
    print("🧪 Hyperparameter Sensitivity Analysis")
    print("=" * 40)
    
    # Create test environment
    env = GridWorld(size=(6, 6), start_pos=(0, 0), goal_pos=(5, 5))
    env.add_obstacles([(1, 1), (2, 2), (3, 3), (4, 4)])
    
    # Test different learning rates
    learning_rates = [0.01, 0.1, 0.3, 0.5]
    results = {}
    
    for lr in learning_rates:
        print(f"\nTesting Learning Rate: {lr}")
        
        agent = QLearningAgent(
            state_size=env.get_state_size(),
            action_size=env.n_actions,
            learning_rate=lr,
            discount_factor=0.95,
            epsilon=0.1
        )
        
        trainer = QLearningTrainer(env, agent)
        trainer.train(num_episodes=500, print_frequency=100)
        
        # Evaluate
        eval_results = trainer.evaluate_agent(num_episodes=50)
        results[lr] = eval_results['avg_reward']
        
        print(f"Final Average Reward: {eval_results['avg_reward']:.2f}")
    
    # Plot results
    plt.figure(figsize=(10, 6))
    plt.plot(learning_rates, [results[lr] for lr in learning_rates], 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Learning Rate')
    plt.ylabel('Average Reward')
    plt.title('Learning Rate vs Performance')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    return results

def main():
    """Main function to run the Q-Learning Grid World project"""
    
    print("🚀 Q-Learning Grid World Project")
    print("Beginner Reinforcement Learning")
    print("=" * 40)
    
    # Create environment
    print("\n📋 Setting up Grid World Environment...")
    env = GridWorld(size=(8, 8), start_pos=(0, 0), goal_pos=(7, 7))
    
    # Add obstacles
    obstacles = [(2, 2), (3, 2), (4, 2), (2, 4), (3, 4), (4, 4), (5, 6), (6, 6)]
    env.add_obstacles(obstacles)
    
    print(f"✅ Environment created:")
    print(f"   Grid size: {env.size}")
    print(f"   Start position: {env.start_pos}")
    print(f"   Goal position: {env.goal_pos}")
    print(f"   Obstacles: {len(obstacles)} positions")
    
    # Visualize environment
    print("\n🖼️ Visualizing Environment...")
    env.render()
    
    # Create agent
    print("\n🤖 Creating Q-Learning Agent...")
    agent = QLearningAgent(
        state_size=env.get_state_size(),
        action_size=env.n_actions,
        learning_rate=0.1,
        discount_factor=0.95,
        epsilon=0.1,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    
    print(f"✅ Agent created:")
    print(f"   State space size: {agent.state_size}")
    print(f"   Action space size: {agent.action_size}")
    print(f"   Learning rate: {agent.learning_rate}")
    print(f"   Discount factor: {agent.discount_factor}")
    print(f"   Initial epsilon: {agent.epsilon}")
    
    # Create trainer
    trainer = QLearningTrainer(env, agent)
    
    # Train agent
    print("\n🎯 Training Phase...")
    training_stats = trainer.train(num_episodes=2000, print_frequency=200)
    
    # Visualize training progress
    trainer.visualize_training_progress()
    
    # Evaluate agent
    print("\n📊 Evaluation Phase...")
    eval_results = trainer.evaluate_agent(num_episodes=100)
    
    # Visualize learned policy
    trainer.visualize_learned_policy()
    
    # Demonstrate behavior
    trainer.demonstrate_learned_behavior()
    
    # Show final environment with policy
    print("\n🎯 Final Environment with Learned Policy:")
    env.render(agent=agent, show_q_values=True)
    
    print(f"\n🎓 Project Summary:")
    print(f"   ✅ Successfully implemented Q-Learning algorithm")
    print(f"   ✅ Trained agent for {len(training_stats['episode_rewards'])} episodes")
    print(f"   ✅ Final success rate: {eval_results['success_rate']:.1%}")
    print(f"   ✅ Average steps to goal: {eval_results['avg_steps']:.1f}")
    print(f"   ✅ Final average reward: {eval_results['avg_reward']:.2f}")
    print(f"   ✅ Q-table converged with {agent.state_size}x{agent.action_size} entries")
    
    # Additional experiments
    print(f"\n🧪 Running Additional Experiments...")
    
    # Test different environments
    environments = create_sample_environments()
    print(f"   Created {len(environments)} test environments")
    
    # Hyperparameter experiment
    print(f"   Running hyperparameter sensitivity analysis...")
    param_results = run_hyperparameter_experiment()
    
    print(f"\n✅ Q-Learning Grid World Project Complete!")
    print(f"   📚 Key concepts demonstrated:")
    print(f"      - Markov Decision Process formulation")
    print(f"      - Q-Learning with temporal difference updates")
    print(f"      - Epsilon-greedy exploration strategy")
    print(f"      - Policy extraction from Q-values")
    print(f"      - Convergence analysis and evaluation")
    
    return {
        'environment': env,
        'agent': agent,
        'trainer': trainer,
        'training_stats': training_stats,
        'evaluation': eval_results,
        'environments': environments,
        'hyperparameter_results': param_results
    }

if __name__ == "__main__":
    project_results = main()