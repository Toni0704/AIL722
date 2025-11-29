
'''
This file contains the configs used for Model creation and training. You need to give your best hyperparameters and the configs you used to get the best results for 
every environment and experiment.  These configs will be automatically loaded and used to create and train your model in our servers.
'''
#You can add extra keys or modify to the values of the existing keys in bottom level of the dictionary.
#DONT CHANGE THE OVERALL STRUCTURE OF THE DICTIONARY. 

configs = {
    
    
    'InvertedPendulum-v4': {
        "PPO":{
            #You can add or change the keys here
                "hyperparameters": {
                    "total_timesteps": 1000000 ,
                    "algorithm": 'PPO',
                    "log_interval" : 500,
                    "eval_freq" : 5000,
                    "save_freq" : 50000,
                    "Run_name" :'Run',
                    
                },            
        },
        
         "A2C":{
            #You can add or change the keys here
                "hyperparameters": {
                    "total_timesteps": 1000000,
                    "algorithm": 'A2C',
                    "log_interval" : 500,
                    "eval_freq" : 5000,
                    "save_freq" : 50000,
                    "Run_name" :'Run',
                    
                },            
        },
    },
    
    # 'HalfCheetah-v4': {
        
    #      "PPO":{
    #         #You can add or change the keys here
    #             "hyperparameters": {
    #                 "total_timesteps": 1000000 ,
    #                 "algorithm": 'PPO',
    #                 "log_interval" : 500,
    #                 "eval_freq" : 5000,
    #                 "save_freq" : 50000,
    #                 "Run_name" :'Run',
                    
    #             },            
    #     },
    #      "A2C":{
    #         #You can add or change the keys here
    #             "hyperparameters": {
    #                 "total_timesteps": 1000000,
    #                 "algorithm": 'A2C',
    #                 "log_interval" : 500,
    #                 "eval_freq" : 5000,
    #                 "save_freq" : 50000,
    #                 "Run_name" : 'Run',
              
    #             },            
    #     },
    # },
    
    

    # 'Hopper-v4': {
        
    #    "PPO":{
    #         #You can add or change the keys here
    #             "hyperparameters": {
    #                 "total_timesteps": 1000000 ,
    #                 "algorithm": 'PPO',
    #                 "log_interval" : 500,
    #                 "eval_freq" : 5000,
    #                 "save_freq" : 50000,
    #                 "Run_name" :'Run',
                    
    #             },            
    #     },
    #    "A2C":{
    #         #You can add or change the keys here
    #             "hyperparameters": {
    #                 "total_timesteps": 1000000,
    #                 "algorithm": 'A2C',
    #                 "log_interval" : 500,
    #                 "eval_freq" : 5000,
    #                 "save_freq" : 50000,
    #                 "Run_name" : 'Run',
            
    #             },            
    #     },
    # },
     # === HALF CHEETAH (Harder - Needs stability) ===
    # 'HalfCheetah-v4': {
    #      "PPO":{
    #             "hyperparameters": {
    #                 "total_timesteps": 1000000,
    #                 "algorithm": 'PPO',
    #                 "log_interval" : 500,
    #                 "eval_freq" : 5000,
    #                 "save_freq" : 50000,
    #                 "Run_name" :'Run',
                    
    #                 # TUNED PARAMETERS (RL Zoo):
    #                 "learning_rate": 3e-4,
    #                 "n_steps": 2048,         # Collect more experience before updating
    #                 "batch_size": 64,        # Standard batch size
    #                 "n_epochs": 10,          # Train more on each batch
    #                 "gamma": 0.99,           # Focus on long-term rewards
    #                 "gae_lambda": 0.95,
    #                 "clip_range": 0.2,
    #                 "ent_coef": 0.0,         # Entropy 0 is usually fine for Cheetah
    #             },            
    #     },
    #      "A2C":{
    #             "hyperparameters": {
    #                 "total_timesteps": 1000000,
    #                 "algorithm": 'A2C',
    #                 "log_interval" : 500,
    #                 "eval_freq" : 5000,
    #                 "save_freq" : 50000,
    #                 "Run_name" : 'Run',
                    
    #                 # TUNED PARAMETERS:
    #                 "learning_rate": 7e-4,
    #                 "n_steps": 5,
    #                 "gamma": 0.99,
    #                 "ent_coef": 0.0,
    #                 "vf_coef": 0.5,
    #                 "max_grad_norm": 0.5,    # Prevents "exploding gradients" (flipping over)
    #             },            
    #     },
    # },
    
    # # === HOPPER (Tricky - Needs Exploration) ===
    # 'Hopper-v4': {
    #    "PPO":{
    #             "hyperparameters": {
    #                 "total_timesteps": 1000000,
    #                 "algorithm": 'PPO',
    #                 "log_interval" : 500,
    #                 "eval_freq" : 5000,
    #                 "save_freq" : 50000,
    #                 "Run_name" :'Run',
                    
    #                 # TUNED PARAMETERS:
    #                 "learning_rate": 3e-4,
    #                 "n_steps": 2048,
    #                 "batch_size": 64,
    #                 "n_epochs": 10,
    #                 "gamma": 0.99,
    #                 "gae_lambda": 0.95,
    #                 "clip_range": 0.2,
    #                 # If it still jumps in place, try increasing this to 0.01 
    #                 # to force it to try new things (exploration)
    #                 "ent_coef": 0.0, 
    #             },            
    #     },
    #    "A2C":{
    #             "hyperparameters": {
    #                 "total_timesteps": 1000000,
    #                 "algorithm": 'A2C',
    #                 "log_interval" : 500,
    #                 "eval_freq" : 5000,
    #                 "save_freq" : 50000,
    #                 "Run_name" : 'Run',
                    
    #                 # TUNED PARAMETERS:
    #                 "learning_rate": 7e-4,
    #                 "n_steps": 5,
    #                 "gamma": 0.99,
    #                 "ent_coef": 0.0,
    #                 "vf_coef": 0.5,
    #             },            
    #     },
    # },
    # === HALF CHEETAH (Refined to stop flipping) ===
    'HalfCheetah-v4': {
         "PPO":{
                "hyperparameters": {
                    "total_timesteps": 1000000,
                    "algorithm": 'PPO',
                    "log_interval" : 500,
                    "eval_freq" : 5000,
                    "save_freq" : 50000,
                    "Run_name" :'Run',
                    
                    # CHANGES:
                    # 1. Lower LR (2.5e-4) to prevent "violent" updates that flip it.
                    # 2. Clip Range (0.1) restricts how much the policy changes per step.
                    # 3. Batch Size (128) smooths out the noise.
                    "learning_rate": 2.5e-4, 
                    "n_steps": 2048,         
                    "batch_size": 128,       
                    "n_epochs": 10,          
                    "gamma": 0.99,           
                    "gae_lambda": 0.95,
                    "clip_range": 0.1,       # Stricter clipping
                    "ent_coef": 0.0,         
                },            
        },
         "A2C":{
                "hyperparameters": {
                    "total_timesteps": 1000000,
                    "algorithm": 'A2C',
                    "log_interval" : 500,
                    "eval_freq" : 5000,
                    "save_freq" : 50000,
                    "Run_name" : 'Run',
                    
                    # CHANGES:
                    # 1. Added Entropy (0.01) to punish "sliding upside down" (local optima).
                    # 2. Lower LR (4e-4) for stability.
                    "learning_rate": 4e-4, 
                    "n_steps": 5,
                    "gamma": 0.99,
                    "ent_coef": 0.01,        # Force exploration!
                    "vf_coef": 0.5,
                    "max_grad_norm": 0.5,    
                },            
        },
    },
    
    # === HOPPER (Refined for Balance) ===
    'Hopper-v4': {
       "PPO":{
                "hyperparameters": {
                    "total_timesteps": 1000000,
                    "algorithm": 'PPO',
                    "log_interval" : 500,
                    "eval_freq" : 5000,
                    "save_freq" : 50000,
                    "Run_name" :'Run',
                    
                    # CHANGES:
                    # 1. Drastically Lower LR (1e-4). Hopper falls if it learns too fast.
                    # 2. Added Entropy (0.001) to encourage trying new balancing acts.
                    "learning_rate": 1e-4,   
                    "n_steps": 2048,
                    "batch_size": 64,
                    "n_epochs": 10,
                    "gamma": 0.99,
                    "gae_lambda": 0.95,
                    "clip_range": 0.2,
                    "ent_coef": 0.001,       # Crucial for Hopper initialization
                },            
        },
       "A2C":{
                "hyperparameters": {
                    "total_timesteps": 1000000,
                    "algorithm": 'A2C',
                    "log_interval" : 500,
                    "eval_freq" : 5000,
                    "save_freq" : 50000,
                    "Run_name" : 'Run',
                    
                    # CHANGES:
                    # 1. Increased n_steps (5 -> 20). A2C needs to see further ahead to know it will fall.
                    # 2. Lower LR.
                    "learning_rate": 5e-4,
                    "n_steps": 20,           # Longer horizon
                    "gamma": 0.99,
                    "ent_coef": 0.005,
                    "vf_coef": 0.5,
                },            
        },
    },
    }
    
    