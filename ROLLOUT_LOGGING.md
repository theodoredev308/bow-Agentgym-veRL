# 📝 Rollout Logging for AgentGym Training

This document explains the rollout logging feature added for debugging and analyzing AgentGym training trajectories.

## 🎯 What Gets Logged

For each training step, the system logs detailed information about every rollout trajectory:

### Per-Trajectory Information:

```json
{
    "task_name": "babyai",           // AgentGym task name
    "item_id": 42,                   // Specific task instance ID
    
    "conversations": [               // Full multi-turn conversation
        {
            "role": "user",
            "content": "You are in a room..."
        },
        {
            "role": "assistant",
            "content": "go to the red ball"
        }
    ],
    "num_rounds": 5,                 // Number of interaction rounds
    
    "reward": 0.9875,                // Final reward/score
    "done": true,                    // Whether task completed
    
    "prompt_length": 258,            // Initial prompt tokens
    "response_length": 642,          // Generated response tokens
    "total_length": 900,             // Total sequence length
    
    "global_step": 20,               // Training step number
    "gpu_rank": 0,                   // GPU rank that generated this
    "do_sample": true                // Sampling vs greedy
}
```

## 📂 Log Structure

```
/workspace/sn120/verl/rollout_logs/
├── step0/
│   ├── rank0.json      # Trajectories from GPU 0
│   ├── rank1.json      # (if multi-GPU)
│   └── ...
├── step5/
│   └── rank0.json
├── step10/
│   └── rank0.json
└── ...
```

**Note:** With `test_freq=50`, logs are saved every 50 steps by default. You can adjust this by changing the validation frequency.

## 🔧 Configuration

The logging is controlled by a single parameter:

```bash
actor_rollout_ref.rollout.rollout_log_dir=/workspace/sn120/verl/rollout_logs
```

- **To enable:** Set to a directory path (already configured in your script)
- **To disable:** Remove the parameter or set to `null`

## 📊 Analyzing Logs

Use the provided analysis script to quickly inspect rollout logs:

### 1. Analyze Latest Step

```bash
python analyze_rollout_logs.py --latest
```

Output:
```
📊 ROLLOUT LOGS ANALYSIS - STEP 50
================================================================================

📝 Rank 0: 512 trajectories

================================================================================
📈 AGGREGATE STATISTICS
================================================================================
Total Trajectories: 512

🎯 Performance:
  Average Reward:    0.8642
  Success Rate:      87.50%
  Min Reward:        0.0000
  Max Reward:        0.9987

🔄 Interaction:
  Average Rounds:    6.34
  Min Rounds:        1
  Max Rounds:        10

📏 Token Statistics:
  Avg Prompt Length:   258 tokens
  Avg Response Length: 687 tokens
  Avg Total Length:    945 tokens
  Max Total Length:    1536 tokens

🎮 Tasks:
  babyai: 512 trajectories

⚠️  Failed Tasks (64):
  - babyai item_23 (rank 0): reward=0.000, rounds=10
  - babyai item_45 (rank 0): reward=0.000, rounds=8
  ...
```

### 2. Analyze Specific Step

```bash
python analyze_rollout_logs.py --step 20
```

### 3. Analyze Specific Rank

```bash
python analyze_rollout_logs.py --step 20 --rank 0
```

### 4. View Detailed Trajectory

```bash
python analyze_rollout_logs.py --step 20 --rank 0 --trajectory 5
```

Output:
```
🔍 TRAJECTORY DETAIL - Step 20, Rank 0, Index 5
================================================================================

Task: babyai
Item ID: 42
Global Step: 20
Reward: 0.9875
Done: True
Num Rounds: 5
Do Sample: True

📊 Token Statistics:
  Prompt Length:   258
  Response Length: 642
  Total Length:    900

💬 Conversation (11 messages):
================================================================================

👤 USER:
You are in a room. In front of you, you see...

🤖 ASSISTANT:
go to the red ball

👤 USER:
You are now in front of the red ball...

🤖 ASSISTANT:
pick up the red ball
...
```

## 🎯 Use Cases

### 1. **Debug Failed Tasks**
```bash
# Find which tasks are failing
python analyze_rollout_logs.py --latest

# Examine a specific failed trajectory
python analyze_rollout_logs.py --step 20 --rank 0 --trajectory 5
```

### 2. **Track Training Progress**
```bash
# Compare rewards across steps
for step in 0 20 40 60; do
    echo "Step $step:"
    python analyze_rollout_logs.py --step $step | grep "Average Reward"
done
```

### 3. **Analyze Response Quality**
```bash
# Look at specific examples
python analyze_rollout_logs.py --step 50 --rank 0 --trajectory 0
```

### 4. **Token Length Monitoring**
```bash
# Check if responses are hitting length limits
python analyze_rollout_logs.py --latest | grep "Max Total Length"
```

## 💾 Storage Considerations

### Storage Usage:

With current configuration:
- **512 trajectories per step** (64 batch × 8 rollouts)
- **~5-10 rounds per trajectory** (avg)
- **~2KB per trajectory** (avg with conversations)

**Estimated:** ~1MB per training step

For 15 epochs × ~100 steps = 1500 steps → **~1.5GB total**

### Managing Storage:

**Option 1: Reduce logging frequency**
```bash
# Log every 10 steps instead of every 5
trainer.test_freq=10
```

**Option 2: Clean old logs**
```bash
# Keep only recent logs
find /workspace/sn120/verl/rollout_logs -name "step*" -type d | \
    sort -V | head -n -50 | xargs rm -rf
```

**Option 3: Compress old logs**
```bash
cd /workspace/sn120/verl/rollout_logs
tar -czf old_logs.tar.gz step{0..100}/
rm -rf step{0..100}/
```

## 🐛 Troubleshooting

### Logs not being generated?

Check:
1. `rollout_log_dir` is set in training script
2. Directory is writable: `mkdir -p /workspace/sn120/verl/rollout_logs`
3. Look for errors: `grep "Rollout Logging" <training_output>`

### Missing some steps?

- Logs are only generated during **validation steps** (controlled by `trainer.test_freq`)
- Training-only steps don't log (by design, to save time)

### Empty log files?

- Check if rollout completed successfully
- Look for "Failed to log rollout" errors in training output

## 📈 Advanced: Custom Analysis

You can write custom analysis scripts using the JSON format:

```python
import json

# Load logs
with open('/workspace/sn120/verl/rollout_logs/step20/rank0.json') as f:
    trajectories = json.load(f)

# Custom analysis
high_reward_convos = [
    t for t in trajectories 
    if t['reward'] > 0.9
]

print(f"Found {len(high_reward_convos)} high-reward trajectories")

# Analyze conversation patterns
for traj in high_reward_convos[:5]:
    print(f"\nTask {traj['item_id']}: {traj['reward']:.3f}")
    for msg in traj['conversations']:
        print(f"  {msg['role']}: {msg['content'][:50]}...")
```

## ✅ What's Already Configured

Your training script (`run_sn120_top_model.sh`) is **already configured** with:

```bash
actor_rollout_ref.rollout.rollout_log_dir=/workspace/sn120/verl/rollout_logs
```

**The logging will start automatically** when you run training!

---

**Questions?** Check the logs with:
```bash
python analyze_rollout_logs.py --latest
```

