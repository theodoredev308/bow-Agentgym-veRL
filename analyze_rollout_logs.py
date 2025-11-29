#!/usr/bin/env python3
"""
Helper script to analyze rollout logs generated during AgentGym training.

Usage:
    python analyze_rollout_logs.py --step 20
    python analyze_rollout_logs.py --step 20 --rank 0
    python analyze_rollout_logs.py --latest
"""

import json
import os
import argparse
from pathlib import Path
from collections import defaultdict


def analyze_step_logs(log_dir, step, rank=None):
    """Analyze logs for a specific training step."""
    step_dir = Path(log_dir) / f"step{step}"
    
    if not step_dir.exists():
        print(f"❌ Step directory not found: {step_dir}")
        return
    
    # Get all rank files
    rank_files = sorted(step_dir.glob("rank*.json"))
    
    if not rank_files:
        print(f"❌ No log files found in {step_dir}")
        return
    
    # Filter by rank if specified
    if rank is not None:
        rank_files = [f for f in rank_files if f.name == f"rank{rank}.json"]
        if not rank_files:
            print(f"❌ No log file found for rank {rank}")
            return
    
    print(f"\n{'='*80}")
    print(f"📊 ROLLOUT LOGS ANALYSIS - STEP {step}")
    print(f"{'='*80}\n")
    
    all_stats = {
        'total_trajectories': 0,
        'rewards': [],
        'num_rounds': [],
        'prompt_lengths': [],
        'response_lengths': [],
        'total_lengths': [],
        'success_rate': 0,
        'tasks': defaultdict(int),
        'failed_tasks': []
    }
    
    for rank_file in rank_files:
        rank_num = rank_file.stem.replace('rank', '')
        
        with open(rank_file, 'r') as f:
            trajectories = json.load(f)
        
        print(f"📝 Rank {rank_num}: {len(trajectories)} trajectories")
        
        for traj in trajectories:
            all_stats['total_trajectories'] += 1
            all_stats['rewards'].append(traj['reward'])
            all_stats['num_rounds'].append(traj['num_rounds'])
            all_stats['prompt_lengths'].append(traj['prompt_length'])
            all_stats['response_lengths'].append(traj['response_length'])
            all_stats['total_lengths'].append(traj['total_length'])
            all_stats['tasks'][traj['task_name']] += 1
            
            if traj['reward'] == 0 or not traj['done']:
                all_stats['failed_tasks'].append({
                    'task': traj['task_name'],
                    'item_id': traj['item_id'],
                    'reward': traj['reward'],
                    'rounds': traj['num_rounds'],
                    'rank': rank_num
                })
    
    # Calculate statistics
    n = all_stats['total_trajectories']
    avg_reward = sum(all_stats['rewards']) / n
    avg_rounds = sum(all_stats['num_rounds']) / n
    avg_prompt_len = sum(all_stats['prompt_lengths']) / n
    avg_response_len = sum(all_stats['response_lengths']) / n
    avg_total_len = sum(all_stats['total_lengths']) / n
    success_rate = sum(1 for r in all_stats['rewards'] if r > 0) / n * 100
    
    print(f"\n{'='*80}")
    print(f"📈 AGGREGATE STATISTICS")
    print(f"{'='*80}")
    print(f"Total Trajectories: {n}")
    print(f"\n🎯 Performance:")
    print(f"  Average Reward:    {avg_reward:.4f}")
    print(f"  Success Rate:      {success_rate:.2f}%")
    print(f"  Min Reward:        {min(all_stats['rewards']):.4f}")
    print(f"  Max Reward:        {max(all_stats['rewards']):.4f}")
    
    print(f"\n🔄 Interaction:")
    print(f"  Average Rounds:    {avg_rounds:.2f}")
    print(f"  Min Rounds:        {min(all_stats['num_rounds'])}")
    print(f"  Max Rounds:        {max(all_stats['num_rounds'])}")
    
    print(f"\n📏 Token Statistics:")
    print(f"  Avg Prompt Length:   {avg_prompt_len:.0f} tokens")
    print(f"  Avg Response Length: {avg_response_len:.0f} tokens")
    print(f"  Avg Total Length:    {avg_total_len:.0f} tokens")
    print(f"  Max Total Length:    {max(all_stats['total_lengths'])} tokens")
    
    print(f"\n🎮 Tasks:")
    for task, count in sorted(all_stats['tasks'].items()):
        print(f"  {task}: {count} trajectories")
    
    # Show failed tasks
    if all_stats['failed_tasks']:
        print(f"\n⚠️  Failed Tasks ({len(all_stats['failed_tasks'])}):")
        for fail in all_stats['failed_tasks'][:10]:  # Show first 10
            print(f"  - {fail['task']} item_{fail['item_id']} (rank {fail['rank']}): "
                  f"reward={fail['reward']:.3f}, rounds={fail['rounds']}")
        if len(all_stats['failed_tasks']) > 10:
            print(f"  ... and {len(all_stats['failed_tasks']) - 10} more")
    
    print(f"\n{'='*80}\n")


def show_trajectory_detail(log_dir, step, rank, trajectory_idx):
    """Show detailed information for a specific trajectory."""
    step_dir = Path(log_dir) / f"step{step}"
    rank_file = step_dir / f"rank{rank}.json"
    
    if not rank_file.exists():
        print(f"❌ Log file not found: {rank_file}")
        return
    
    with open(rank_file, 'r') as f:
        trajectories = json.load(f)
    
    if trajectory_idx >= len(trajectories):
        print(f"❌ Trajectory index {trajectory_idx} out of range (0-{len(trajectories)-1})")
        return
    
    traj = trajectories[trajectory_idx]
    
    print(f"\n{'='*80}")
    print(f"🔍 TRAJECTORY DETAIL - Step {step}, Rank {rank}, Index {trajectory_idx}")
    print(f"{'='*80}\n")
    
    print(f"Task: {traj['task_name']}")
    print(f"Item ID: {traj['item_id']}")
    print(f"Global Step: {traj['global_step']}")
    print(f"Reward: {traj['reward']:.4f}")
    print(f"Done: {traj['done']}")
    print(f"Num Rounds: {traj['num_rounds']}")
    print(f"Do Sample: {traj['do_sample']}")
    
    print(f"\n📊 Token Statistics:")
    print(f"  Prompt Length:   {traj['prompt_length']}")
    print(f"  Response Length: {traj['response_length']}")
    print(f"  Total Length:    {traj['total_length']}")
    
    print(f"\n💬 Conversation ({len(traj['conversations'])} messages):")
    print(f"{'='*80}")
    
    for i, msg in enumerate(traj['conversations']):
        role_icon = "👤" if msg['role'] == 'user' else "🤖"
        print(f"\n{role_icon} {msg['role'].upper()}:")
        content = msg['content']
        # Truncate long content
        if len(content) > 500:
            print(f"{content[:500]}...")
            print(f"[... {len(content) - 500} more characters]")
        else:
            print(content)
    
    print(f"\n{'='*80}\n")


def find_latest_step(log_dir):
    """Find the latest step directory."""
    log_path = Path(log_dir)
    if not log_path.exists():
        return None
    
    step_dirs = sorted(log_path.glob("step*"))
    if not step_dirs:
        return None
    
    latest = step_dirs[-1]
    return int(latest.name.replace('step', ''))


def main():
    parser = argparse.ArgumentParser(description='Analyze AgentGym rollout logs')
    parser.add_argument('--log-dir', type=str, default='/workspace/sn120/verl/rollout_logs',
                        help='Directory containing rollout logs')
    parser.add_argument('--step', type=int, help='Training step to analyze')
    parser.add_argument('--latest', action='store_true', help='Analyze latest step')
    parser.add_argument('--rank', type=int, help='Specific GPU rank to analyze')
    parser.add_argument('--trajectory', type=int, help='Show detailed trajectory (requires --rank)')
    
    args = parser.parse_args()
    
    if args.latest:
        step = find_latest_step(args.log_dir)
        if step is None:
            print(f"❌ No log directories found in {args.log_dir}")
            return
        print(f"🔍 Found latest step: {step}")
    elif args.step is not None:
        step = args.step
    else:
        print("❌ Please specify --step or --latest")
        parser.print_help()
        return
    
    if args.trajectory is not None:
        if args.rank is None:
            print("❌ --trajectory requires --rank")
            return
        show_trajectory_detail(args.log_dir, step, args.rank, args.trajectory)
    else:
        analyze_step_logs(args.log_dir, step, args.rank)


if __name__ == '__main__':
    main()

