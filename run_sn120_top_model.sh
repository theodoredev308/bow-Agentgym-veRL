# Tested successfully on the hiyouga/verl:ngc-th2.6.0-cu126-vllm0.8.4-flashinfer0.2.2-cxx11abi0 image.
# It outperforms the Qwen3 4B base model by two percentage points on the test set of BabyAI.

set -x

ulimit -u 131072 2>/dev/null || ulimit -u unlimited
ulimit -n 131072 2>/dev/null || ulimit -n unlimited  
ulimit -s 16384

env_server_url="http://127.0.0.1:36001"

# Limit Ray resources to prevent thread exhaustion
# export RAY_MAX_NUM_WORKERS=1
# export OMP_NUM_THREADS=1
# export TOKENIZERS_PARALLELISM=false
# export MKL_NUM_THREADS=1
# export NUMEXPR_NUM_THREADS=1
# export OPENBLAS_NUM_THREADS=1
# export VECLIB_MAXIMUM_THREADS=1
# export RAY_BACKEND_LOG_LEVEL=error
# export GRPC_VERBOSITY=ERROR
# export RAY_DEDUP_LOGS=1
# export RAY_object_store_memory=500000000
# export PYTHONUNBUFFERED=1

# Limit PyTorch threads
export TORCH_NUM_THREADS=1
export TORCH_NUM_INTEROP_THREADS=1

cd /workspace/sn120/verl

source /workspace/sn120/verl/venv/bin/activate

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_file=/workspace/sn120/AgentGym-RL-Data-ID/train/babyai_train.json \
    data.val_file=/workspace/sn120/AgentGym-RL-Data-ID/eval/babyai_test.json \
    data.train_batch_size=32 \
    data.max_prompt_length=512 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.prompt_key="item_id" \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=/workspace/sn120/top_model_151 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=agentgym_vllm \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.33 \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.rollout.prompt_length=512 \
    actor_rollout_ref.rollout.response_length=1024 \
    actor_rollout_ref.rollout.max_model_len=8192 \
    actor_rollout_ref.rollout.send_interval=0.01 \
    actor_rollout_ref.rollout.rollout_log_dir=/workspace/sn120/verl/rollout_logs \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.agentgym_config.task_name=babyai \
    actor_rollout_ref.rollout.agentgym_config.env_addr=${env_server_url} \
    actor_rollout_ref.rollout.agentgym_config.max_rounds=10 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    reward_model.enable=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name='verl_grpo_example_babyai' \
    trainer.experiment_name='sn120_top_model_151' \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=10 \
    trainer.total_epochs=15 $@