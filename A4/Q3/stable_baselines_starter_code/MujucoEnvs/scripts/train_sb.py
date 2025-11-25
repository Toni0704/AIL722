import os
import time
import argparse
import sys
import imageio
import tqdm

# Ensure we can import from the parent directory
sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

import gymnasium as gym
import numpy as np
import torch
import random

import config as exp_config
import utils.utils as utils
import utils.pytorch_util as ptu
from utils.logger import Logger

def set_global_seeds(seed):
    """Sets random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    # If the environment allows seeding, it usually happens in the Agent or Env creation.
    # Since we don't see the Agent code, setting these globals is the best safety net.

def setup_agent(args, configs):
    from agents.mujoco_agents import SBAgent as Agent
    global agent, env
    
    # We pass the env_name and hyperparameters. 
    # Note: If SBAgent accepts a 'seed' argument, it would be passed here, 
    # but global seeding (above) handles most cases.
    agent = Agent(args.env_name, **configs['hyperparameters'])
    env = agent.env
    
    if args.load_checkpoint is not None:
        agent.load_checkpoint(args.load_checkpoint)
    
def train_agent():
    print(f"Starting training for {args.env_name} using {args.algo} (Seed: {args.seed})")
    agent.learn() 
    
# def test_agent(args):
#     import numpy as np
#     from tqdm import tqdm
#     import cv2
    
#     obs, _ = env.reset() # Gym v26+ returns (obs, info)
#     rewards = []
#     image_obs =  []
    
#     print("Collecting frames for evaluation...")
#     for k in tqdm(range(1000)): # Increased to 1000 steps for a longer video
#         action, _ = agent.get_action(obs)
      
#         # Handle Gym API changes if necessary (obs, reward, terminated, truncated, info)
#         step_result = env.step(action)
#         if len(step_result) == 5:
#             obs, rew, terminated, truncated, info = step_result
#             done = terminated or truncated
#         else:
#             obs, rew, done, info = step_result
            
#         # Render frame
#         img = env.render()
#         if img is not None:
#             image_obs.append(img)
            
#         rewards.append(rew)
        
#         if done:
#             obs, _ = env.reset()

#     print(f"Mean reward: {np.mean(rewards)}")
    
#     if len(image_obs) > 0:
#         height, width, layers = image_obs[0].shape
#         size = (width,height)
        
#         # Filename now includes Algo and Env for clarity
#         filename = f'{args.env_name}_{args.algo}_video.mp4'
#         out = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*'mp4v'), 30, size)
        
#         for i in range(len(image_obs)):
#             # CV2 uses BGR, Gym uses RGB. Convert usually needed:
#             rgb_img = cv2.cvtColor(image_obs[i], cv2.COLOR_RGB2BGR)
#             out.write(rgb_img)
#         out.release()
#         print(f"Video saved to {filename}")
#     else:
#         print("No image observations collected. Check render_mode.")

def test_agent(args):
    print(f"Recording GIF for {args.env_name}...")
    
    # --- HYBRID RESET LOGIC (Fixes ValueError) ---
    reset_result = env.reset()
    if isinstance(reset_result, tuple):
        obs = reset_result[0] # New Gym (v26+) returns (obs, info)
    else:
        obs = reset_result    # Old Gym (v21-25) returns obs only
    
    image_obs = []
    
    # Collect frames (500 steps = ~16 seconds)
    for k in range(500): 
        action, _ = agent.get_action(obs)
        
        # --- HYBRID STEP LOGIC (Fixes unpacking errors) ---
        step_result = env.step(action)
        
        if len(step_result) == 5:
            # New Gym: obs, reward, terminated, truncated, info
            obs, rew, terminated, truncated, info = step_result
            done = terminated or truncated
        else:
            # Old Gym: obs, reward, done, info
            obs, rew, done, info = step_result
            
        # --- RENDER LOGIC ---
        try:
            # Try standard render first
            img = env.render()
            
            # Fallback for environments that require specific mode flags
            if img is None:
                try:
                    img = env.render(mode='rgb_array')
                except:
                    pass

            if img is not None:
                image_obs.append(img)
                
        except Exception as e:
            # If rendering fails completely, we skip the frame
            pass
        
        if done:
            # Reset environment if episode finishes
            reset_result = env.reset()
            if isinstance(reset_result, tuple):
                obs = reset_result[0]
            else:
                obs = reset_result

    # Save as GIF using imageio
    if len(image_obs) > 0:
        filename = f'{args.env_name}_{args.algo}_evaluation.gif'
        print(f"Saving GIF to {filename}...")
        try:
            imageio.mimsave(filename, image_obs, fps=30, loop=0)
            print(f"Success! Saved {filename}")
        except Exception as e:
            print(f"Error saving GIF: {e}")
    else:
        print("Error: No frames captured. Ensure your environment supports rendering.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--env_name', type=str, required=True, help="Environment ID (e.g. Hopper-v4)")
    parser.add_argument('--test', action='store_true', help="Run in test mode (no training)")
    parser.add_argument('--load_checkpoint', type=str, help="Path to model checkpoint")
    
    # === ADDED THESE ARGUMENTS ===
    parser.add_argument('--algo', type=str, default='A2C', choices=['A2C', 'PPO'], help="Algorithm to use")
    parser.add_argument('--seed', type=int, default=1, help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    # 1. Set the Random Seed
    set_global_seeds(args.seed)

    # 2. Select Config dynamically based on Algo argument
    if args.algo not in exp_config.configs[args.env_name]:
        raise ValueError(f"Algorithm {args.algo} not found in config for {args.env_name}")
        
    configs = exp_config.configs[args.env_name][args.algo]

    setup_agent(args, configs)
    
    if args.test:
        test_agent(args)
    else:
        train_agent()