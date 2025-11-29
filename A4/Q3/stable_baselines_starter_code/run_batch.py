import subprocess
import time

# Configuration
# envs = ["InvertedPendulum-v4", "Hopper-v4", "HalfCheetah-v4"]
envs = ["Hopper-v4"]
algos = ["A2C"]
seeds = [1, 2, 3]

# Path to your training script
script_path = "MujucoEnvs/scripts/train_sb.py"

print(f"Starting training batch...")
print(f"Total runs scheduled: {len(envs) * len(algos) * len(seeds)}")

for env in envs:
    for algo in algos:
        for seed in seeds:
            print(f"\n--------------------------------------------------")
            print(f"Running: Algo={algo} | Env={env} | Seed={seed}")
            print(f"--------------------------------------------------")
            
            # Construct the command
            # Note: We add log naming so you can tell them apart in Tensorboard
            cmd = [
                "python3", script_path,
                "--env_name", env,
                "--algo", algo,
                "--seed", str(seed)
            ]
            
            try:
                # Run the command and wait for it to finish
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                print(f"Error occurred while running {env} with {algo}: {e}")
            except KeyboardInterrupt:
                print("Process interrupted by user.")
                exit()

print("\nAll experiments completed!")