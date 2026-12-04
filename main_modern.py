import os, yaml
import datetime
from pathlib import Path
from torch import distributed as dist
from accelerate import Accelerator, DistributedDataParallelKwargs, InitProcessGroupKwargs
from denoising_diffusion_pytorch import Unet3D, GaussianDiffusion, Trainer
from src.utils import *

def main():

    ### User input ###
    # define run name, if run name already exists and is not 'pretrained', load_model_step must be provided
    run_name = 'resnet_1block_test2'  # change to your run name

    if run_name == 'pretrained':
        load_model_step = 200000  # pretrained model was trained for 200k steps
    else:
        load_model_step = 200000  # train new model (or change this in case you want to load your own pretrained model)
    
    # number of predictions to generate for each conditioning
    num_preds = 10

    # guidance scale as defined in 'Classifier-Free Diffusion Guidance' (https://arxiv.org/abs/2207.12598)
    guidance_scale = 5.

    # change to your '<your_wandb_username>' if you want to log to wandb
    wandb_username = None
    ###

    print("STEP 1: Starting main_modern.py", flush=True)

    # initialize distributed training
    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=True
    )

    ip_kwargs = InitProcessGroupKwargs(
        backend='nccl',
        timeout=datetime.timedelta(seconds=1800)
    )  # required to prevent timeout error when nonequal distribution of samplings to GPUs
    accelerator = Accelerator(mixed_precision='fp16', kwargs_handlers=[ddp_kwargs, ip_kwargs], log_with='wandb' if wandb_username is not None else None)

    print("STEP 2: Accelerator initialized", flush=True)

    # store data in given directory
    cur_dir = '$HOME/NonlinearMechQuarter1'  # local path to repo
    vast_dir = '/cosmos/vast/scratch/dyvo/'  # path to vast scratch directory
    run_dir = vast_dir + 'nonlinearmech_runs/' + run_name + '/'  # path to store results

    # path to target stress-strain curves
    target_labels_dir = vast_dir + 'data/target_responses.csv'

    # check if directory exists
    if os.path.exists(run_dir):
        if load_model_step is None:
            accelerator.print('Directory already exists, please change run_name to train new model or provide load_model_step')
            return
        # extract model parameters from given yaml
        config = yaml.safe_load(Path(run_dir + 'model/model.yaml').read_text())
    else:
        # extract model parameters from created yaml
        config = yaml.safe_load(Path('model.yaml').read_text())
        accelerator.wait_for_everyone()
        # save model parameters in run_dir    
        if accelerator.is_main_process:
            # create folder for all saved files
            os.makedirs(run_dir + '/training')
            os.makedirs(run_dir + '/model')
            with open(run_dir + 'model/model.yaml', 'w') as file:
                yaml.dump(config, file)

    print("STEP 3: Configuration loaded", flush=True)

    model = Unet3D(
        dim = config['unet_dim'],
        dim_mults = (1, 2, 4, 8),
        num_resenet_blocks = 2,
        channels = len(config['selected_channels']),
        attn_heads = config['unet_attn_heads'],
        attn_dim_head = config['unet_attn_dim_head'],
        init_dim = None,
        init_kernel_size = 7,
        use_sparse_linear_attn = config['unet_use_sparse_linear_attn'],
        resnet_groups = config['unet_resnet_groups'],
        cond_bias = True,
        cond_attention = config['unet_cond_attention'],
        cond_attention_tokens = config['unet_cond_attention_tokens'],
        cond_att_GRU = config['unet_cond_att_GRU'],
        use_temporal_attention_cond = config['unet_temporal_att_cond'],
        cond_to_time = config['unet_cond_to_time'],
        per_frame_cond = config['per_frame_cond'],
        padding_mode = config['padding_mode'],
    )

    
    print("STEP 4: U-Net initialized", flush=True)

    diffusion = GaussianDiffusion(
        model,
        image_size = 96,
        channels = len(config['selected_channels']),
        num_frames = 11,
        timesteps = config['train_timesteps'],
        loss_type = 'l1',
        use_dynamic_thres = config['use_dynamic_thres'],
        sampling_timesteps = config['sampling_timesteps'],
    )

    print("STEP 5: Diffusion initialized", flush=True)

    data_dir = vast_dir + 'data/' + config['reference_frame'] + '/training/'
    data_dir_validation = vast_dir + 'data/' + config['reference_frame'] + '/validation/'

    print("STEP 6: Initializing Trainer", flush=True)

    trainer = Trainer(
        diffusion,
        folder = data_dir,
        validation_folder = data_dir_validation,
        results_folder = run_dir,
        selected_channels = config['selected_channels'],
        train_batch_size = config['batch_size'],
        test_batch_size = config['batch_size'],
        train_lr = config['learning_rate'],
        save_and_sample_every = 20000,
        train_num_steps = 200000,
        ema_decay = 0.995,
        log = False,
        null_cond_prob = 0.1,
        per_frame_cond = config['per_frame_cond'],
        reference_frame = config['reference_frame'],
        run_name = run_name,
        accelerator = accelerator,
        wandb_username = wandb_username
    )

    print("STEP 7: Trainer initialized", flush=True)
    print("STEP 8: Beginning checkpoint loading / training", flush=True)

    trainer.train(load_model_step=load_model_step, num_samples=4, num_preds=num_preds)

    print("STEP 9: Trainer.train() completed", flush=True)
    print("STEP 10: Beginning target predictions", flush=True)

    trainer.eval_target(target_labels_dir, guidance_scale=guidance_scale, num_preds=num_preds)

    print("STEP 11: Target predictions completed", flush=True)

    trainer.accelerator.end_training()

if __name__ == '__main__':
    main()