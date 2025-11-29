# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
AgentGym-compatible vLLM rollout that interacts with AgentGym environments.
This is ported from AgentGym-RL to support environment-based RL training.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import List, Generator
from omegaconf import OmegaConf
import torch
import torch.distributed
from torch.nn.utils.rnn import pad_sequence
from tensordict import TensorDict
from torch.distributed.device_mesh import DeviceMesh
from tqdm import tqdm

from verl import DataProto
from verl.workers.rollout.base import BaseRollout
from verl.third_party.vllm import LLM
from verl.workers.config.rollout import RolloutConfig
from verl.workers.config.model import HFModelConfig
from vllm import SamplingParams

import os
import json
import time
from verl.utils.model import compute_position_id_with_mask
from verl.utils.torch_functional import pad_sequence_to_length
from verl.utils.agentgym.client import init_env_client
from .agentgym_schemas import RolloutHandler, Message, _pre_process_inputs


class AgentGymvLLMRollout(BaseRollout):
    """vLLM rollout for AgentGym environment-based training."""

    def __init__(self, config: RolloutConfig, model_config: HFModelConfig, device_mesh: DeviceMesh):
        """Initialize AgentGym vLLM rollout.

        Args:
            config: Rollout configuration
            model_config: Model configuration
            device_mesh: Device mesh for distributed training
        """
        super().__init__(config, model_config, device_mesh)

        # Get AgentGym config - it should be set via actor_rollout_ref.rollout.agentgym_config
        # Access from the parent omega config
        agentgym_config_dict = {}
        if hasattr(config, 'agentgym_config') and config.agentgym_config is not None:
            if OmegaConf.is_config(config.agentgym_config):
                agentgym_config_dict = OmegaConf.to_container(config.agentgym_config)
            else:
                agentgym_config_dict = config.agentgym_config
        self.agentgym_config = agentgym_config_dict
        
        # Initialize required parameters
        model_path = model_config.local_path
        tokenizer = model_config.tokenizer
        model_hf_config = model_config.hf_config
        trust_remote_code = model_config.trust_remote_code
        
        assert not (not config.enforce_eager and config.free_cache_engine), \
            "disable CUDA graph (enforce_eager = False) if free cache engine"

        tensor_parallel_size = config.get('tensor_model_parallel_size', 1)
        assert tensor_parallel_size <= torch.distributed.get_world_size(), \
            "tensor parallel size should be less than or equal to the world size"
        max_num_batched_tokens = config.get('max_num_batched_tokens', 8192)

        # Calculate max_model_len
        max_model_len = int(config.max_model_len or config.prompt_length + config.response_length)
        
        # Load format
        load_format = "dummy" if config.load_format.startswith("dummy") else config.load_format

        self.inference_engine = LLM(
            model=model_path,
            enable_sleep_mode=config.free_cache_engine,
            tensor_parallel_size=tensor_parallel_size,
            distributed_executor_backend="external_launcher",
            dtype=config.dtype,
            enforce_eager=config.enforce_eager,
            gpu_memory_utilization=config.gpu_memory_utilization,
            disable_custom_all_reduce=True,
            skip_tokenizer_init=False,
            max_model_len=max_model_len,
            load_format=load_format,
            disable_log_stats=config.disable_log_stats,
            max_num_batched_tokens=max_num_batched_tokens,
            enable_chunked_prefill=config.enable_chunked_prefill,
            trust_remote_code=trust_remote_code,
        )

        kwargs_sampling = dict(
            n=1,
            logprobs=0,  # can be set to 0 and let actor to recompute
            max_tokens=config.response_length,
        )
        
        kwargs_sampling["detokenize"] = False

        # supporting adding any sampling params from the config file
        for k in config.keys():
            if hasattr(SamplingParams(), str(k)):
                kwargs_sampling[k] = config.get(k)
        kwargs_sampling["n"] = 1  # because we have repeated task n times

        print(f"AgentGym sampling params kwargs: {kwargs_sampling}")
        self.sampling_params = SamplingParams(**kwargs_sampling)

        self.pad_token_id = tokenizer.pad_token_id
        self.tokenizer = tokenizer

    @contextmanager
    def update_sampling_params(self, **kwargs):
        """Context manager to temporarily update sampling params."""
        old_sampling_params_args = {}
        if kwargs:
            for key, value in kwargs.items():
                if hasattr(self.sampling_params, key):
                    old_value = getattr(self.sampling_params, key)
                    old_sampling_params_args[key] = old_value
                    setattr(self.sampling_params, key, value)
        yield
        # roll back to previous sampling params
        for key, value in old_sampling_params_args.items():
            setattr(self.sampling_params, key, value)

    def preprocess_prompt_to_rollout_handler(self, prompts: DataProto, n: int) -> List[RolloutHandler]:
        """Convert prompts to rollout handlers for AgentGym interaction."""
        assert "raw_prompt" in prompts.non_tensor_batch.keys(), \
            "raw_prompt is not in non_tensor_batch, need to set data.return_raw_chat=True"
        handler_list = []
        for i, raw_prompt in enumerate(prompts.non_tensor_batch["raw_prompt"]):
            for _ in range(n):
                # only keep not pad part
                input_ids = _pre_process_inputs(self.pad_token_id, prompts.batch['input_ids'][i])
                attention_mask = _pre_process_inputs(0, prompts.batch['attention_mask'][i])
                position_ids = compute_position_id_with_mask(torch.tensor(attention_mask)).tolist()
                handler = RolloutHandler(
                    messages=[
                        Message(role=prompt["role"], content=prompt["content"]) for prompt in raw_prompt
                    ],
                    task_name=prompts.non_tensor_batch["item_id"][i].split("_")[0],
                    item_id=int(prompts.non_tensor_batch["item_id"][i].split("_")[-1]),
                    score=0,
                    done=False,
                    input_ids=list(input_ids),
                    prompt_ids=list(input_ids),
                    response_ids=[],
                    attention_mask=list(attention_mask),
                    prompt_attention_mask=list(attention_mask),
                    response_attention_mask=[],
                    position_ids=list(position_ids),
                    prompt_position_ids=list(position_ids),
                    response_position_ids=[],
                    loss_mask=[0] * len(input_ids),
                    prompt_loss_mask=[0] * len(input_ids),
                    response_loss_mask=[],
                    max_response_len=self.config.response_length,
                    max_model_len=min(self.config.max_model_len, 
                                     self.config.prompt_length + self.config.response_length)
                )
                assert len(handler.input_ids) == len(handler.attention_mask) == \
                       len(handler.position_ids) == len(handler.loss_mask), \
                    f"RolloutHandler has mismatched length: input_ids={len(handler.input_ids)}, " \
                    f"attention_mask={len(handler.attention_mask)}, position_ids={len(handler.position_ids)}, " \
                    f"loss_mask={len(handler.loss_mask)}"
                handler_list.append(handler)
        return handler_list

    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        """Generate sequences by interacting with AgentGym environments."""
        global_steps = prompts.meta_info.get('global_steps', None)
        max_rounds = prompts.meta_info.get('max_rounds', self.agentgym_config.get('max_rounds', 10))
        cur_device = prompts.batch["input_ids"].device

        do_sample = prompts.meta_info.get('do_sample', True)
        if not do_sample:
            kwargs = {
                'best_of': 1,
                'top_p': 1.0,
                'top_k': -1,
                'min_p': 0.0,
                'temperature': 0
            }

        # SIMPLIFIED APPROACH: The trainer in current verl handles repetition itself
        # We should NOT repeat the prompts here. Just use the batch as-is.
        # The incoming batch size already reflects the correct number of rollouts.
        tensor_batch_size = prompts.batch['input_ids'].size(0)
        non_tensor_batch_size = len(prompts.non_tensor_batch["raw_prompt"])
        
        # Debug logging
        print(f"[DEBUG AgentGym Rollout] tensor_batch_size={tensor_batch_size}, non_tensor_batch_size={non_tensor_batch_size}, config.n={self.config.n}, do_sample={prompts.meta_info.get('do_sample', True)}")
        
        # Use tensor_batch_size as the actual batch size (don't multiply)
        batch_size = tensor_batch_size
        
        # Create one handler per incoming sample
        rollout_handler_ls = []
        for i in range(tensor_batch_size):
            # Map to the original index in non-tensor batch
            # If batches are repeated, multiple tensor samples map to same non-tensor sample
            original_idx = i if tensor_batch_size == non_tensor_batch_size else (i % non_tensor_batch_size)
            raw_prompt = prompts.non_tensor_batch["raw_prompt"][original_idx]
            
            input_ids = _pre_process_inputs(self.pad_token_id, prompts.batch['input_ids'][i])
            attention_mask = _pre_process_inputs(0, prompts.batch['attention_mask'][i])
            position_ids = compute_position_id_with_mask(torch.tensor(attention_mask)).tolist()
            
            handler = RolloutHandler(
                messages=[
                    Message(role=prompt["role"], content=prompt["content"]) for prompt in raw_prompt
                ],
                task_name=prompts.non_tensor_batch["item_id"][original_idx].split("_")[0],
                item_id=int(prompts.non_tensor_batch["item_id"][original_idx].split("_")[-1]),
                score=0,
                done=False,
                input_ids=list(input_ids),
                prompt_ids=list(input_ids),
                response_ids=[],
                attention_mask=list(attention_mask),
                prompt_attention_mask=list(attention_mask),
                response_attention_mask=[],
                position_ids=list(position_ids),
                prompt_position_ids=list(position_ids),
                response_position_ids=[],
                loss_mask=[0] * len(input_ids),
                prompt_loss_mask=[0] * len(input_ids),
                response_loss_mask=[],
                max_response_len=self.config.response_length,
                max_model_len=min(self.config.max_model_len, 
                                 self.config.prompt_length + self.config.response_length)
            )
            rollout_handler_ls.append(handler)
        
        print(f"[DEBUG AgentGym Rollout] Final batch_size={batch_size}, len(rollout_handler_ls)={len(rollout_handler_ls)}")
        
        # Convert dict to object for init_env_client
        class AgentGymArgs:
            def __init__(self, config_dict):
                self.task_name = config_dict.get('task_name', 'babyai')
                self.env_addr = config_dict.get('env_addr', 'http://127.0.0.1:36001')
                self.max_retries = config_dict.get('max_retries', 10)
        
        agentgym_args = AgentGymArgs(self.agentgym_config)
        env_clients = [init_env_client(agentgym_args) for _ in range(batch_size)]
        send_interval = self.config.get('send_interval', 0.01)
        time.sleep(send_interval) # take a break before sending request
        all_done_flag = False
        
        # Initialize environments
        for idx, rollout_handler in enumerate(rollout_handler_ls):
            try:
                env_clients[idx].reset(rollout_handler.item_id)
                task = env_clients[idx].observe()
                rollout_handler.add_user_message(self.tokenizer, task)
            except TimeoutError:
                print(f"Reset Timeout: AgentGym Env Timeout. item id = {rollout_handler.item_id}")
                rollout_handler.done = True
                rollout_handler.score = 0

        rounds = 0
        task_rounds = [0] * batch_size
        rollout_bar = tqdm(total=max_rounds, desc="Running rounds", 
                          disable=torch.distributed.get_rank() != 0)
        
        def agent_step(i, idx):
            """Execute one agent step in the environment."""
            content = self.tokenizer.decode(response_ids[i], skip_special_tokens=True)
            rollout_handler_ls[idx].add_assistant_message(self.tokenizer, content)
            task_rounds[idx] += 1
            try:
                step_output = env_clients[idx].step(content)
                state, rollout_handler_ls[idx].score, rollout_handler_ls[idx].done = (
                    step_output.state,
                    step_output.reward,
                    step_output.done,
                )
                rollout_handler_ls[idx].add_user_message(self.tokenizer, state)
                return step_output.done
            except Exception as e:
                rollout_handler_ls[idx].score = 0
                rollout_handler_ls[idx].done = True
                print(f"Rollout step Error: {e} item id = {rollout_handler_ls[idx].item_id}")
                return True
        
        # Main interaction loop
        while rounds < max_rounds and not all_done_flag:
            # get generation prompt
            generation_prompt_idxs = []
            not_done_idxs = []
            for idx, rollout_handler in enumerate(rollout_handler_ls):
                if not rollout_handler.done:
                    generation_prompt_idxs.append(rollout_handler.get_generation_prompt(self.tokenizer))
                    not_done_idxs.append(idx)

            rollout_bar.set_description(f"Rounds {rounds + 1}/{max_rounds} | Active agents per gpu: {len(not_done_idxs)}")
            
            # Generate responses from model
            if len(not_done_idxs) > 0:
                # Prepare inputs in the format expected by modern vLLM API (0.7+)
                vllm_inputs = [{"prompt_token_ids": prompt_ids} for prompt_ids in generation_prompt_idxs]
                with self.update_sampling_params(**kwargs):
                    outputs = self.inference_engine.generate(
                        prompts=vllm_inputs,
                        sampling_params=self.sampling_params,
                        use_tqdm=False)
                response_ids = [out.outputs[0].token_ids for out in outputs]
                all_done_flag = True
                time.sleep(send_interval) # take a break before sending request
                
                # Execute environment steps in parallel
                with ThreadPoolExecutor(max_workers=len(not_done_idxs)) as executor:
                    step_dones = list(executor.map(
                        lambda args: agent_step(*args), [(i, idx) for i, idx in enumerate(not_done_idxs)]
                    ))
                    all_done_flag = all(step_dones)
            else:
                all_done_flag = True
                
            rounds += 1
            rollout_bar.update(1)
        
        # Process results
        rollout_bar.close()
        response_ids, response_attention_mask, response_position_ids, response_loss_mask = [], [], [], []
        scores, messages = [], []
        
        for rollout_handler in rollout_handler_ls:
            # check length
            rollout_handler.truncate_output_ids()
            assert len(rollout_handler.input_ids) == len(rollout_handler.attention_mask) == \
                   len(rollout_handler.position_ids) == len(rollout_handler.loss_mask), \
                f"Rollout Handler has different length of {len(rollout_handler.input_ids)=}, " \
                f"{len(rollout_handler.attention_mask)=}, {len(rollout_handler.position_ids)=}, " \
                f"{len(rollout_handler.loss_mask)=}"
            assert len(rollout_handler.input_ids) <= self.config.max_model_len, \
                f"Rollout Handler has sequence length {len(rollout_handler.input_ids)} > " \
                f"max_sequence_length {self.config.max_model_len}"

            response_ids.append(torch.tensor(rollout_handler.response_ids, dtype=torch.int, device=cur_device))
            response_attention_mask.append(torch.tensor(rollout_handler.response_attention_mask, dtype=torch.int, device=cur_device))
            response_position_ids.append(torch.tensor(rollout_handler.response_position_ids, dtype=torch.int, device=cur_device))
            response_loss_mask.append(torch.tensor(rollout_handler.response_loss_mask, dtype=torch.int, device=cur_device))
            scores.append(rollout_handler.score)
            messages.append(rollout_handler.messages)
        
        # pad to length
        response_ids = pad_sequence(response_ids, batch_first=True, padding_value=self.pad_token_id)
        if response_ids.shape[1] < self.config.response_length:
            response_ids = pad_sequence_to_length(response_ids, self.config.response_length, self.pad_token_id)
        response_attention_mask = pad_sequence(response_attention_mask, batch_first=True, padding_value=0)
        if response_attention_mask.shape[1] < self.config.response_length:
            response_attention_mask = pad_sequence_to_length(response_attention_mask, self.config.response_length, 0)
        response_loss_mask = pad_sequence(response_loss_mask, batch_first=True, padding_value=0)
        if response_loss_mask.shape[1] < self.config.response_length:
            response_loss_mask = pad_sequence_to_length(response_loss_mask, self.config.response_length, 0)
        response_length = response_ids.size(1)
        delta_position_ids = torch.arange(1, response_length + 1, device=cur_device)
        delta_position_ids = delta_position_ids.unsqueeze(0).repeat(batch_size, 1)
        input_ids = prompts.batch['input_ids']  # (bs, prompt_length)
        prompt_length = input_ids.size(-1)
        # left-padded attention_mask
        attention_mask = prompts.batch['attention_mask']
        position_ids = prompts.batch['position_ids']
        
        # Don't repeat - trainer has already handled repetition
        # Use tensors as-is
        response_position_ids = position_ids[:, -1:] + delta_position_ids

        seq = torch.cat((input_ids, response_ids), dim=-1)
        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)
        position_ids = torch.cat((position_ids, response_position_ids), dim=-1)
        response_mask = response_loss_mask

        # Create reward tensor from environment scores
        reward_tensor = torch.zeros_like(response_ids, dtype=torch.float32) # (bs, response_length)
        valid_response_length = attention_mask[:, prompt_length:].sum(dim=-1)
        for i in range(len(scores)):
            reward_tensor[i, valid_response_length[i].item() - 1] = scores[i]

        # Log rollout trajectories for debugging
        rollout_log_dir = self.config.get('rollout_log_dir', None)
        if global_steps and rollout_log_dir:
            try:
                os.makedirs(os.path.join(rollout_log_dir, f"step{global_steps}"), exist_ok=True)
                with open(os.path.join(rollout_log_dir, 
                                      f"step{global_steps}/rank{torch.distributed.get_rank()}.json"), "w") as f:
                    json_msg = []
                    for idx, msgs in enumerate(messages):
                        records = {
                            # Task information
                            "task_name": rollout_handler_ls[idx].task_name,
                            "item_id": rollout_handler_ls[idx].item_id,
                            
                            # Interaction details
                            "conversations": [msg.to_dict() for msg in msgs],
                            "num_rounds": task_rounds[idx],
                            
                            # Results
                            "reward": scores[idx],
                            "done": rollout_handler_ls[idx].done,
                            
                            # Token statistics
                            "prompt_length": len(rollout_handler_ls[idx].prompt_ids),
                            "response_length": len(rollout_handler_ls[idx].response_ids),
                            "total_length": len(rollout_handler_ls[idx].input_ids),
                            
                            # Metadata
                            "global_step": global_steps,
                            "gpu_rank": torch.distributed.get_rank(),
                            "do_sample": prompts.meta_info.get('do_sample', True),
                        }
                        json_msg.append(records)
                    json.dump(json_msg, f, ensure_ascii=True, indent=4)
                    print(f"[Rollout Logging] Saved {len(json_msg)} rollout trajectories to {rollout_log_dir}/step{global_steps}/rank{torch.distributed.get_rank()}.json")
            except Exception as e:
                print(f"[Rollout Logging] Failed to log rollout: {e}")

        # close clients
        for client in env_clients:
            try:
                client.close()
            except Exception as e:
                print(f"Error during closing env: {e}")

        batch = TensorDict(
            {
                'prompts': input_ids,
                'responses': response_ids,
                'input_ids': seq,
                'attention_mask': attention_mask,
                'position_ids': position_ids,
                'response_mask': response_mask,
                'rm_scores': reward_tensor,  # Use rm_scores so reward manager returns it directly
                'task_rounds': torch.tensor(task_rounds, dtype=torch.float32).to(input_ids.device),
                'task_scores': reward_tensor
            },
            batch_size=batch_size)

        return DataProto(batch=batch)
    
    async def resume(self, tags: list[str]):
        """Resume the rollout engine.
        
        Since we're using LLM in eager mode without sleep/wake infrastructure,
        this is a no-op.
        """
        pass
    
    async def release(self):
        """Release resources.
        
        Since we're using LLM in eager mode without sleep/wake infrastructure,
        this is a no-op.
        """
        pass
    
    async def update_weights(self, weights: Generator[tuple[str, torch.Tensor], None, None], **kwargs):
        """Update model weights.
        
        Args:
            weights: A generator that yields the name of the weight tensor and the tensor itself.
        """
        from verl.utils.vllm.patch import patch_vllm_moe_model_weight_loader
        from vllm.model_executor.model_loader.utils import process_weights_after_loading
        
        peft_config = kwargs.get("peft_config", None)
        base_sync_done = kwargs.get("base_sync_done", False)
        
        if peft_config and base_sync_done:
            # LoRA not yet implemented for AgentGym rollout
            raise NotImplementedError("LoRA is not yet supported for AgentGym rollout")
        else:
            # Load full model weights
            model = self.inference_engine.llm_engine.model_executor.driver_worker.worker.model_runner.model
            patch_vllm_moe_model_weight_loader(model)
            model.load_weights(weights)
            vllm_config = self.inference_engine.llm_engine.vllm_config.model_config
            device = next(model.parameters()).device
            process_weights_after_loading(model, vllm_config, device)
